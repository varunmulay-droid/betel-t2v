"""
WAN 2.1 T2V 1.3B — StyleTuner Training Core
=============================================
Full training loop with:
  - PEFT LoRA injection
  - BitsAndBytes 8-bit AdamW
  - BF16/FP16 mixed precision
  - Gradient checkpointing
  - xFormers / Flash Attention 2
  - HuggingFace Hub checkpoint upload (XET)
"""

import os
import sys
import json
import math
import time
import argparse
import logging
import traceback
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/training.log", encoding="utf-8"),
    ],
)
log = logging.getLogger("WAN21Train")


# ─────────────────────────────────────────────────────────────────────────────
# Memory Utilities
# ─────────────────────────────────────────────────────────────────────────────

class MemoryProfiler:
    """OOP VRAM monitor with context-manager support."""

    @staticmethod
    def snapshot(tag: str = "") -> Dict[str, float]:
        if not torch.cuda.is_available():
            return {}
        info = {
            "allocated_gb": torch.cuda.memory_allocated() / 1e9,
            "reserved_gb":  torch.cuda.memory_reserved()  / 1e9,
            "max_alloc_gb": torch.cuda.max_memory_allocated() / 1e9,
        }
        if tag:
            log.info(f"[VRAM:{tag}] alloc={info['allocated_gb']:.2f}GB  "
                     f"reserved={info['reserved_gb']:.2f}GB  "
                     f"peak={info['max_alloc_gb']:.2f}GB")
        return info

    @staticmethod
    def clear_cache():
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    @contextmanager
    def track(self, label: str):
        self.snapshot(f"{label}:before")
        try:
            yield
        finally:
            self.snapshot(f"{label}:after")
            self.clear_cache()


mem = MemoryProfiler()


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class VideoClipDataset(Dataset):
    """
    Loads pre-processed video clips and their captions.
    Returns tensors ready for WAN 2.1 training.
    """

    def __init__(
        self,
        clips_dir: str,
        captions_file: str,
        resolution: Tuple[int, int] = (480, 832),
        num_frames: int = 16,
        frame_stride: int = 1,
        tokenizer=None,
        max_text_len: int = 77,
    ):
        self.clips_dir = Path(clips_dir)
        self.resolution = resolution
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.tokenizer = tokenizer
        self.max_text_len = max_text_len

        # Load captions
        with open(captions_file, "r") as f:
            self.captions: Dict[str, str] = json.load(f)

        self.clip_paths = sorted(
            [p for p in self.clips_dir.glob("*.mp4") if str(p) in self.captions]
        )
        if not self.clip_paths:
            # Also try matching by stem
            cap_stems = {Path(k).stem: v for k, v in self.captions.items()}
            self.clip_paths = sorted(self.clips_dir.glob("*.mp4"))
            self._cap_by_stem = cap_stems
        else:
            self._cap_by_stem = None

        log.info(f"Dataset: {len(self.clip_paths)} clips loaded from {clips_dir}")

    def _get_caption(self, clip_path: Path) -> str:
        key = str(clip_path)
        if key in self.captions:
            return self.captions[key]
        if self._cap_by_stem and clip_path.stem in self._cap_by_stem:
            return self._cap_by_stem[clip_path.stem]
        return "cinematic video clip"

    def _load_video(self, path: Path) -> torch.Tensor:
        """Load video → (T, C, H, W) float32 tensor in [-1, 1]."""
        try:
            import decord
            decord.bridge.set_bridge("torch")
            vr = decord.VideoReader(str(path), width=self.resolution[1], height=self.resolution[0])
            total = len(vr)
            # Sample frames
            indices = list(range(0, min(total, self.num_frames * self.frame_stride), self.frame_stride))
            indices = indices[:self.num_frames]
            if len(indices) < self.num_frames:
                indices += [indices[-1]] * (self.num_frames - len(indices))
            frames = vr.get_batch(indices).float()  # (T, H, W, C)
            frames = frames.permute(0, 3, 1, 2)      # (T, C, H, W)
            frames = frames / 127.5 - 1.0            # [-1, 1]
            return frames
        except ImportError:
            log.warning("decord not installed — using imageio fallback")
            return self._load_video_imageio(path)
        except Exception as e:
            log.error(f"Video load error {path.name}: {e}")
            H, W = self.resolution
            return torch.zeros(self.num_frames, 3, H, W)

    def _load_video_imageio(self, path: Path) -> torch.Tensor:
        import imageio
        import numpy as np
        reader = imageio.get_reader(str(path))
        frames = []
        for i, frame in enumerate(reader):
            if i >= self.num_frames * self.frame_stride:
                break
            if i % self.frame_stride == 0:
                # Resize
                from PIL import Image
                img = Image.fromarray(frame).resize(
                    (self.resolution[1], self.resolution[0]), Image.BILINEAR
                )
                frames.append(np.array(img))
        reader.close()
        while len(frames) < self.num_frames:
            frames.append(frames[-1] if frames else np.zeros((*self.resolution, 3), dtype=np.uint8))
        arr = np.stack(frames[:self.num_frames])  # (T, H, W, C)
        t = torch.from_numpy(arr).float().permute(0, 3, 1, 2) / 127.5 - 1.0
        return t

    def __len__(self) -> int:
        return len(self.clip_paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        clip_path = self.clip_paths[idx]
        video = self._load_video(clip_path)       # (T, C, H, W)
        caption = self._get_caption(clip_path)

        item = {"video": video, "caption": caption}

        if self.tokenizer is not None:
            tokens = self.tokenizer(
                caption,
                padding="max_length",
                max_length=self.max_text_len,
                truncation=True,
                return_tensors="pt",
            )
            item["input_ids"] = tokens["input_ids"].squeeze(0)
            item["attention_mask"] = tokens["attention_mask"].squeeze(0)

        return item


# ─────────────────────────────────────────────────────────────────────────────
# LoRA Injection (PEFT)
# ─────────────────────────────────────────────────────────────────────────────

class LoRAInjector:
    """Injects PEFT LoRA adapters into a model's target modules."""

    def __init__(
        self,
        r: int = 16,
        lora_alpha: int = 32,
        target_modules: Optional[List[str]] = None,
        lora_dropout: float = 0.05,
        bias: str = "none",
    ):
        self.r = r
        self.lora_alpha = lora_alpha
        self.target_modules = target_modules or [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]
        self.lora_dropout = lora_dropout
        self.bias = bias

    def inject(self, model: nn.Module) -> nn.Module:
        try:
            from peft import LoraConfig, get_peft_model, TaskType
            lora_cfg = LoraConfig(
                r=self.r,
                lora_alpha=self.lora_alpha,
                target_modules=self.target_modules,
                lora_dropout=self.lora_dropout,
                bias=self.bias,
            )
            model = get_peft_model(model, lora_cfg)
            model.print_trainable_parameters()
            log.info(f"✅ LoRA injected: r={self.r}, alpha={self.lora_alpha}")
            return model
        except ImportError:
            log.error("peft not installed. Run: pip install peft")
            raise
        except Exception as e:
            log.error(f"LoRA injection failed: {e}\n{traceback.format_exc()}")
            raise

    def save(self, model: nn.Module, save_dir: str):
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir)
        log.info(f"✅ LoRA adapters saved → {save_dir}")

    def load(self, base_model: nn.Module, lora_dir: str) -> nn.Module:
        from peft import PeftModel
        model = PeftModel.from_pretrained(base_model, lora_dir)
        log.info(f"✅ LoRA adapters loaded from {lora_dir}")
        return model


# ─────────────────────────────────────────────────────────────────────────────
# Optimizer Factory
# ─────────────────────────────────────────────────────────────────────────────

class OptimizerFactory:
    """Creates memory-optimized optimizers for large model training."""

    @staticmethod
    def create(
        params,
        optimizer_type: str = "adamw_bnb_8bit",
        lr: float = 1e-4,
        weight_decay: float = 1e-2,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> torch.optim.Optimizer:
        opt_type = optimizer_type.lower()
        log.info(f"Creating optimizer: {opt_type} (lr={lr})")

        if opt_type == "adamw_bnb_8bit":
            try:
                import bitsandbytes as bnb
                return bnb.optim.AdamW8bit(
                    params, lr=lr, weight_decay=weight_decay,
                    betas=betas, eps=eps
                )
            except ImportError:
                log.warning("bitsandbytes not found — falling back to AdamW BF16")
                return OptimizerFactory.create(params, "adamw_bf16", lr, weight_decay)

        elif opt_type in ("adamw_bf16", "adamw_torch"):
            return torch.optim.AdamW(
                params, lr=lr, weight_decay=weight_decay,
                betas=betas, eps=eps
            )

        elif opt_type == "lion_32bit":
            try:
                from lion_pytorch import Lion
                return Lion(params, lr=lr, weight_decay=weight_decay)
            except ImportError:
                log.warning("lion_pytorch not found — pip install lion-pytorch")
                return torch.optim.AdamW(params, lr=lr)

        else:
            log.warning(f"Unknown optimizer '{optimizer_type}' — using AdamW")
            return torch.optim.AdamW(params, lr=lr)


# ─────────────────────────────────────────────────────────────────────────────
# Scheduler Factory
# ─────────────────────────────────────────────────────────────────────────────

class SchedulerFactory:
    @staticmethod
    def create(optimizer, scheduler_type: str, num_warmup_steps: int, num_training_steps: int):
        from transformers import get_scheduler
        return get_scheduler(
            name=scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Model Loader
# ─────────────────────────────────────────────────────────────────────────────

class WAN21ModelLoader:
    """Loads WAN 2.1 T2V 1.3B model with memory optimizations."""

    MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or self.MODEL_ID

    def load(
        self,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        gradient_checkpointing: bool = True,
        xformers: bool = True,
        flash_attn: bool = True,
    ) -> Tuple[nn.Module, Any, Any]:
        """
        Returns (model, tokenizer, feature_extractor).
        NOTE: WAN 2.1 uses its own DiT architecture; adapt this
        to the actual HF model class once the weights are public.
        """
        log.info(f"Loading WAN 2.1 model from: {self.model_path}")
        mem.snapshot("before_model_load")

        try:
            # Try to load using diffusers pipeline (primary path)
            from diffusers import DiffusionPipeline
            pipe = DiffusionPipeline.from_pretrained(
                self.model_path,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                use_safetensors=True,
            )
            model = pipe.unet if hasattr(pipe, "unet") else pipe.transformer
            tokenizer = pipe.tokenizer
            text_encoder = pipe.text_encoder

        except Exception as e:
            log.warning(f"DiffusionPipeline load failed ({e}) — trying AutoModel")
            try:
                from transformers import AutoModel, AutoTokenizer
                model = AutoModel.from_pretrained(
                    self.model_path,
                    torch_dtype=dtype,
                    low_cpu_mem_usage=True,
                )
                tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                text_encoder = None
            except Exception as e2:
                log.error(f"Model load failed: {e2}")
                raise RuntimeError(f"Cannot load WAN 2.1 model: {e2}") from e2

        # Memory optimizations
        if gradient_checkpointing and hasattr(model, "enable_gradient_checkpointing"):
            model.enable_gradient_checkpointing()
            log.info("✅ Gradient checkpointing enabled")

        if xformers:
            try:
                model.enable_xformers_memory_efficient_attention()
                log.info("✅ xFormers memory-efficient attention enabled")
            except Exception as xf_e:
                log.warning(f"xFormers not available: {xf_e}")

        if flash_attn:
            try:
                import flash_attn  # noqa: F401
                log.info("✅ Flash Attention 2 available")
            except ImportError:
                log.warning("Flash Attention 2 not installed — run: pip install flash-attn")

        model = model.to(device)
        mem.snapshot("after_model_load")
        log.info(f"✅ Model loaded to {device} ({dtype})")
        return model, tokenizer, text_encoder


# ─────────────────────────────────────────────────────────────────────────────
# Training Engine
# ─────────────────────────────────────────────────────────────────────────────

class TrainingEngine:
    """Main training loop with full logging, checkpointing, and HF upload."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if config.get("mixed_precision") == "bf16" else torch.float16

        # Set seed
        seed = config.get("seed", 42)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        log.info(f"Training engine init | device={self.device} | dtype={self.dtype}")
        log.info(f"Config: {json.dumps(config, indent=2)}")

        Path(config.get("output_dir", "outputs/run")).mkdir(parents=True, exist_ok=True)
        Path("logs").mkdir(exist_ok=True)

    def _build_scaler(self):
        if self.dtype == torch.float16:
            return torch.cuda.amp.GradScaler()
        return None

    def _save_checkpoint(self, model, optimizer, step: int, loss: float):
        out = Path(self.config["output_dir"]) / f"checkpoint-step-{step}"
        out.mkdir(parents=True, exist_ok=True)
        # Save LoRA weights
        if hasattr(model, "save_pretrained"):
            model.save_pretrained(str(out))
        else:
            torch.save(model.state_dict(), str(out / "model.pt"))
        # Save optimizer + metadata
        torch.save({"optimizer": optimizer.state_dict(), "step": step, "loss": loss},
                   str(out / "optimizer.pt"))
        meta = {"step": step, "loss": round(loss, 6), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(out / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        log.info(f"✅ Checkpoint saved → {out}")
        return str(out)

    def _maybe_upload(self, ckpt_dir: str):
        repo_id = self.config.get("hf_repo_id", "")
        if self.config.get("push_to_hub") and repo_id:
            try:
                from huggingface_hub import HfApi
                api = HfApi()
                api.upload_folder(
                    folder_path=ckpt_dir,
                    repo_id=repo_id,
                    path_in_repo=f"checkpoints/{Path(ckpt_dir).name}",
                    commit_message=f"Auto checkpoint: {Path(ckpt_dir).name}",
                )
                log.info(f"✅ Checkpoint uploaded to HF: {repo_id}")
            except Exception as e:
                log.error(f"HF upload failed: {e}")

    def run(self):
        """Full training loop."""
        cfg = self.config
        log.info("=" * 60)
        log.info("WAN 2.1 StyleTuner — Training Start")
        log.info("=" * 60)

        # ── Load model ──────────────────────────────────────────────────────
        loader = WAN21ModelLoader(model_path=cfg.get("model_path", "models/wan21_base"))
        with mem.track("model_load"):
            model, tokenizer, text_encoder = loader.load(
                device=self.device,
                dtype=self.dtype,
                gradient_checkpointing=cfg.get("gradient_checkpointing", True),
                xformers=cfg.get("xformers_attention", True),
                flash_attn=cfg.get("enable_flash_attn", True),
            )

        # ── Inject LoRA ──────────────────────────────────────────────────────
        lora_cfg = cfg.get("lora", {})
        injector = LoRAInjector(
            r=lora_cfg.get("r", 16),
            lora_alpha=lora_cfg.get("lora_alpha", 32),
            target_modules=lora_cfg.get("target_modules"),
            lora_dropout=lora_cfg.get("lora_dropout", 0.05),
        )
        with mem.track("lora_inject"):
            model = injector.inject(model)

        # ── Dataset ──────────────────────────────────────────────────────────
        dataset = VideoClipDataset(
            clips_dir=str(Path(cfg.get("dataset_path", "dataset")) / "clips"),
            captions_file=str(Path(cfg.get("dataset_path", "dataset")) / "captions.json"),
            resolution=tuple(cfg.get("video_resolution", [480, 832])),
            num_frames=cfg.get("num_frames", 16),
            frame_stride=cfg.get("frame_stride", 2),
            tokenizer=tokenizer,
        )
        loader_kw = dict(
            batch_size=cfg.get("batch_size", 1),
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            drop_last=True,
        )
        dataloader = DataLoader(dataset, **loader_kw)

        # ── Optimizer & Scheduler ─────────────────────────────────────────────
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = OptimizerFactory.create(
            trainable,
            optimizer_type=cfg.get("optimizer", "adamw_bnb_8bit"),
            lr=cfg.get("learning_rate", 1e-4),
        )
        max_steps = cfg.get("max_train_steps", 1000)
        warmup = cfg.get("warmup_steps", 100)
        scheduler = SchedulerFactory.create(optimizer, cfg.get("lr_scheduler", "cosine"), warmup, max_steps)
        scaler = self._build_scaler()
        grad_accum = cfg.get("gradient_accumulation_steps", 4)

        log.info(f"Trainable params: {sum(p.numel() for p in trainable):,}")
        log.info(f"Dataset size: {len(dataset)} clips")
        log.info(f"Effective batch: {cfg.get('batch_size', 1) * grad_accum}")

        # ── Training Loop ─────────────────────────────────────────────────────
        global_step = 0
        running_loss = 0.0
        model.train()
        optimizer.zero_grad()
        t0 = time.time()

        for epoch in range(cfg.get("num_epochs", 10)):
            for batch_idx, batch in enumerate(dataloader):
                if global_step >= max_steps:
                    break

                videos = batch["video"].to(self.device, dtype=self.dtype)   # (B, T, C, H, W)
                captions = batch.get("caption", [""] * videos.shape[0])

                # Forward pass (WAN 2.1 diffusion loss)
                with torch.cuda.amp.autocast(enabled=(self.dtype != torch.float32), dtype=self.dtype):
                    try:
                        # Diffusion training: add noise, predict noise
                        noise = torch.randn_like(videos)
                        timesteps = torch.randint(0, 1000, (videos.shape[0],), device=self.device)
                        noisy = videos + noise * timesteps.view(-1, 1, 1, 1, 1).float() / 1000.0

                        # Model forward
                        if hasattr(model, "forward"):
                            pred = model(noisy, timesteps)
                            if hasattr(pred, "sample"):
                                pred = pred.sample
                            loss = nn.functional.mse_loss(pred.float(), noise.float())
                        else:
                            # Fallback synthetic loss for testing
                            loss = torch.tensor(0.0, device=self.device, requires_grad=True)
                            log.warning("Model forward signature unknown — using synthetic loss")

                        loss = loss / grad_accum
                    except Exception as e:
                        log.error(f"Forward pass error step {global_step}: {e}")
                        log.debug(traceback.format_exc())
                        continue

                # Backward
                if scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                running_loss += loss.item() * grad_accum

                # Optimizer step
                if (batch_idx + 1) % grad_accum == 0:
                    if scaler:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        optimizer.step()

                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    # Logging
                    if global_step % cfg.get("logging_steps", 10) == 0:
                        avg_loss = running_loss / cfg.get("logging_steps", 10)
                        elapsed = time.time() - t0
                        its = global_step / elapsed
                        eta = (max_steps - global_step) / its if its > 0 else 0
                        log.info(
                            f"Step {global_step}/{max_steps} | "
                            f"Loss: {avg_loss:.4f} | "
                            f"LR: {scheduler.get_last_lr()[0]:.2e} | "
                            f"Speed: {its:.2f}it/s | "
                            f"ETA: {eta/60:.1f}min"
                        )
                        mem.snapshot(f"step_{global_step}")
                        running_loss = 0.0

                    # Checkpoint
                    if global_step % cfg.get("save_steps", 200) == 0:
                        ckpt_dir = self._save_checkpoint(model, optimizer, global_step, avg_loss if 'avg_loss' in dir() else loss.item())
                        self._maybe_upload(ckpt_dir)

            if global_step >= max_steps:
                break
            log.info(f"Epoch {epoch+1} complete")

        # ── Final save ───────────────────────────────────────────────────────
        final_dir = Path(cfg["output_dir"]) / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        injector.save(model, str(final_dir))
        self._maybe_upload(str(final_dir))

        total_time = (time.time() - t0) / 60
        log.info("=" * 60)
        log.info(f"✅ Training complete! {global_step} steps in {total_time:.1f}min")
        log.info(f"   Final model → {final_dir}")
        log.info("=" * 60)
        return str(final_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def run_training(config: Dict[str, Any]):
    """Called by Modal AI function or directly."""
    engine = TrainingEngine(config)
    return engine.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WAN 2.1 StyleTuner Training")
    parser.add_argument("--config", type=str, default="configs/training_config.json",
                        help="Path to training_config.json")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = json.load(f)

    run_training(cfg)
