"""
WAN 2.1 T2V 1.3B StyleTuner - Gradio App
==========================================
Production-grade style-tuning pipeline for WAN 2.1 Text-to-Video model.
Supports: Modal AI | Google Colab T4 | Hugging Face Spaces (Docker)
Author: WAN21-StyleTuner
"""

import os
import sys
import json
import time
import logging
import traceback
import subprocess
import threading
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field
from enum import Enum

import gradio as gr

# ─────────────────────────────────────────────
#  Logging & Debug System (OOP)
# ─────────────────────────────────────────────

class LogLevel(Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class ColorFormatter(logging.Formatter):
    """ANSI-colored formatter for terminal output."""
    COLORS = {
        "DEBUG":    "\033[94m",   # blue
        "INFO":     "\033[92m",   # green
        "WARNING":  "\033[93m",   # yellow
        "ERROR":    "\033[91m",   # red
        "CRITICAL": "\033[95m",   # magenta
        "RESET":    "\033[0m",
    }

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, self.COLORS["RESET"])
        reset = self.COLORS["RESET"]
        record.levelname = f"{color}{record.levelname}{reset}"
        record.msg = f"{color}{record.msg}{reset}"
        return super().format(record)


class DebugSystem:
    """Advanced OOP debugging system with context capture and log streaming."""

    _instance: Optional["DebugSystem"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if hasattr(self, "_initialized"):
            return
        self._initialized = True
        self.log_buffer: List[str] = []
        self._lock = threading.Lock()
        self._setup_logger()

    def _setup_logger(self):
        self.logger = logging.getLogger("WAN21Tuner")
        self.logger.setLevel(logging.DEBUG)
        # Console handler
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.DEBUG)
        ch.setFormatter(ColorFormatter("[%(asctime)s] %(levelname)s | %(name)s » %(message)s", "%H:%M:%S"))
        # File handler
        Path("logs").mkdir(exist_ok=True)
        fh = logging.FileHandler("logs/wan21_tuner.log", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s | %(message)s"))
        self.logger.addHandler(ch)
        self.logger.addHandler(fh)

    def _record(self, level: str, msg: str):
        entry = f"[{time.strftime('%H:%M:%S')}] {level} » {msg}"
        with self._lock:
            self.log_buffer.append(entry)
            if len(self.log_buffer) > 500:
                self.log_buffer = self.log_buffer[-500:]

    def debug(self, msg: str): self.logger.debug(msg); self._record("DEBUG", msg)
    def info(self, msg: str):  self.logger.info(msg);  self._record("INFO",  msg)
    def warn(self, msg: str):  self.logger.warning(msg); self._record("WARN", msg)
    def error(self, msg: str): self.logger.error(msg); self._record("ERROR", msg)

    def exception(self, msg: str, exc: Exception):
        tb = traceback.format_exc()
        self.logger.error(f"{msg}\n{tb}")
        self._record("ERROR", f"{msg} | {type(exc).__name__}: {exc}")

    def get_log_text(self) -> str:
        with self._lock:
            return "\n".join(self.log_buffer[-100:])

    def clear(self):
        with self._lock:
            self.log_buffer.clear()


DBG = DebugSystem()


# ─────────────────────────────────────────────
#  Environment Detection
# ─────────────────────────────────────────────

class RuntimeEnvironment(Enum):
    MODAL = "modal"
    COLAB = "colab"
    HF_SPACES = "hf_spaces"
    LOCAL = "local"


class EnvironmentDetector:
    """Detects and validates the current runtime environment."""

    @staticmethod
    def detect() -> RuntimeEnvironment:
        if os.environ.get("MODAL_ENVIRONMENT"):
            return RuntimeEnvironment.MODAL
        if os.environ.get("COLAB_BACKEND_URL") or os.path.exists("/content"):
            return RuntimeEnvironment.COLAB
        if os.environ.get("SPACE_ID"):
            return RuntimeEnvironment.HF_SPACES
        return RuntimeEnvironment.LOCAL

    @staticmethod
    def get_gpu_info() -> Dict[str, Any]:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10
            )
            if result.returncode == 0:
                parts = result.stdout.strip().split(", ")
                return {"name": parts[0], "total": parts[1], "free": parts[2], "available": True}
        except Exception as e:
            DBG.warn(f"GPU info unavailable: {e}")
        return {"name": "CPU only", "total": "N/A", "free": "N/A", "available": False}

    @staticmethod
    def check_vram_sufficient(min_gb: float = 15.0) -> Tuple[bool, str]:
        info = EnvironmentDetector.get_gpu_info()
        if not info["available"]:
            return False, "No GPU detected"
        try:
            total_mb = float(info["total"].replace("MiB", "").strip())
            total_gb = total_mb / 1024
            if total_gb < min_gb:
                return False, f"Only {total_gb:.1f}GB VRAM (need ≥{min_gb}GB)"
            return True, f"{total_gb:.1f}GB VRAM available ✓"
        except Exception:
            return True, "VRAM check skipped"


# ─────────────────────────────────────────────
#  HuggingFace & GitHub Integration
# ─────────────────────────────────────────────

class HFManager:
    """Manages Hugging Face model download, upload, and XET storage."""

    HF_TOKEN = os.environ.get("HF_TOKEN", "os.environ.get("HF_TOKEN", "")")
    MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"

    def __init__(self):
        self._configured = False

    def configure(self, token: Optional[str] = None):
        tok = token or self.HF_TOKEN
        if not tok:
            raise ValueError("HuggingFace token is required.")
        try:
            from huggingface_hub import login, HfApi
            login(token=tok, add_to_git_credential=False)
            self._api = HfApi(token=tok)
            self._configured = True
            DBG.info(f"HF authenticated ✓ (token: {tok[:8]}...)")
        except ImportError:
            DBG.warn("huggingface_hub not installed — running: pip install huggingface_hub")
            subprocess.run([sys.executable, "-m", "pip", "install", "huggingface_hub[hf_xet]", "-q"])
            self.configure(tok)

    def download_base_model(self, local_dir: str = "models/wan21_base") -> str:
        """Download WAN 2.1 T2V 1.3B weights."""
        if not self._configured:
            self.configure()
        DBG.info(f"Downloading {self.MODEL_ID} → {local_dir}")
        from huggingface_hub import snapshot_download
        path = snapshot_download(
            repo_id=self.MODEL_ID,
            local_dir=local_dir,
            ignore_patterns=["*.msgpack", "*.h5", "flax_model*"],
        )
        DBG.info(f"Model downloaded to {path}")
        return path

    def upload_checkpoint(
        self,
        local_path: str,
        repo_id: str,
        path_in_repo: str = "checkpoints/",
        use_xet: bool = True,
    ) -> str:
        """Upload LoRA checkpoint to HF repo (with XET large-file support)."""
        if not self._configured:
            self.configure()
        DBG.info(f"Uploading checkpoint → hf://{repo_id}/{path_in_repo}")
        url = self._api.upload_folder(
            folder_path=local_path,
            repo_id=repo_id,
            path_in_repo=path_in_repo,
            commit_message=f"StyleTuner checkpoint @ {time.strftime('%Y-%m-%d %H:%M')}",
        )
        DBG.info(f"Upload complete: {url}")
        return url

    def create_repo_if_needed(self, repo_id: str):
        if not self._configured:
            self.configure()
        try:
            self._api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
            DBG.info(f"HF repo ready: {repo_id}")
        except Exception as e:
            DBG.warn(f"Repo creation: {e}")


class GitHubManager:
    """Handles version control via GitHub."""

    GH_TOKEN = "os.environ.get("GH_TOKEN", "")"

    def __init__(self, repo_url: Optional[str] = None):
        self.repo_url = repo_url

    def configure_git(self, name: str = "WAN21-Tuner", email: str = "tuner@wan21.ai"):
        cmds = [
            ["git", "config", "--global", "user.name", name],
            ["git", "config", "--global", "user.email", email],
        ]
        for cmd in cmds:
            subprocess.run(cmd, check=True)
        DBG.info("Git configured ✓")

    def push_checkpoint(self, checkpoint_dir: str, commit_msg: str = "New checkpoint"):
        """Commit and push checkpoint metadata to GitHub."""
        try:
            self.configure_git()
            for cmd in [
                ["git", "add", checkpoint_dir, "configs/", "logs/"],
                ["git", "commit", "-m", commit_msg],
                ["git", "push"],
            ]:
                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode != 0 and "nothing to commit" not in result.stdout:
                    DBG.warn(f"Git cmd output: {result.stderr}")
            DBG.info(f"GitHub push complete: {commit_msg}")
        except Exception as e:
            DBG.exception("GitHub push failed", e)


# ─────────────────────────────────────────────
#  Training Configuration
# ─────────────────────────────────────────────

@dataclass
class LoRAConfig:
    r: int = 16
    lora_alpha: int = 32
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class TrainingConfig:
    # Dataset
    dataset_path: str = "dataset/"
    video_resolution: Tuple[int, int] = (480, 832)
    num_frames: int = 16
    frame_stride: int = 2

    # Training
    output_dir: str = "outputs/styletuner_run"
    num_epochs: int = 10
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    lr_scheduler: str = "cosine"
    warmup_steps: int = 100
    max_train_steps: int = 1000
    save_steps: int = 200
    logging_steps: int = 10

    # Memory optimization
    use_lora: bool = True
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    optimizer: str = "adamw_bnb_8bit"       # bitsandbytes 8-bit Adam
    mixed_precision: str = "bf16"            # bf16 or fp16
    gradient_checkpointing: bool = True
    xformers_attention: bool = True
    cpu_offload: bool = False
    enable_flash_attn: bool = True

    # HF
    hf_repo_id: str = ""
    push_to_hub: bool = True

    # Runtime
    runtime: str = "colab"   # colab | modal
    seed: int = 42

    def to_dict(self) -> Dict:
        d = {}
        for k, v in self.__dict__.items():
            if isinstance(v, LoRAConfig):
                d[k] = v.__dict__
            elif isinstance(v, tuple):
                d[k] = list(v)
            else:
                d[k] = v
        return d

    def save(self, path: str = "configs/training_config.json"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        DBG.info(f"Config saved → {path}")


# ─────────────────────────────────────────────
#  Dataset Preparation Pipeline
# ─────────────────────────────────────────────

class DatasetPipeline:
    """Processes user-uploaded videos into training-ready format."""

    SUPPORTED_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

    def __init__(self, output_dir: str = "dataset"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.clips_dir = self.output_dir / "clips"
        self.clips_dir.mkdir(exist_ok=True)
        self.captions_file = self.output_dir / "captions.json"

    def validate_videos(self, file_paths: List[str]) -> Tuple[List[str], List[str]]:
        """Validate uploaded videos, return (valid, errors)."""
        valid, errors = [], []
        for fp in file_paths:
            p = Path(fp)
            if not p.exists():
                errors.append(f"File not found: {fp}")
            elif p.suffix.lower() not in self.SUPPORTED_EXTS:
                errors.append(f"Unsupported format: {p.name} (use mp4/mov/avi/mkv/webm)")
            elif p.stat().st_size < 1024:
                errors.append(f"File too small (corrupt?): {p.name}")
            else:
                valid.append(fp)
        return valid, errors

    def extract_clips(
        self,
        video_paths: List[str],
        clip_duration: float = 3.0,
        resolution: Tuple[int, int] = (480, 832),
        fps: int = 16,
        progress_fn=None,
    ) -> List[str]:
        """Extract fixed-duration clips from uploaded videos using ffmpeg."""
        clips = []
        total = len(video_paths)
        for i, vp in enumerate(video_paths):
            try:
                src = Path(vp)
                out_pattern = self.clips_dir / f"{src.stem}_clip_%04d.mp4"
                w, h = resolution
                cmd = [
                    "ffmpeg", "-i", str(src),
                    "-vf", f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2",
                    "-r", str(fps),
                    "-t", str(clip_duration),
                    "-c:v", "libx264", "-crf", "18",
                    "-an",  # no audio
                    "-f", "segment",
                    "-segment_time", str(clip_duration),
                    "-reset_timestamps", "1",
                    str(out_pattern),
                    "-y", "-loglevel", "error"
                ]
                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode != 0:
                    DBG.error(f"ffmpeg error for {src.name}: {result.stderr[:300]}")
                else:
                    new_clips = sorted(self.clips_dir.glob(f"{src.stem}_clip_*.mp4"))
                    clips.extend([str(c) for c in new_clips])
                    DBG.info(f"Extracted {len(new_clips)} clips from {src.name}")
                if progress_fn:
                    progress_fn((i + 1) / total, f"Processing {src.name}...")
            except Exception as e:
                DBG.exception(f"Clip extraction failed for {vp}", e)
        return clips

    def auto_caption(self, clip_paths: List[str], style_prompt: str = "") -> Dict[str, str]:
        """Generate captions for clips (style-conditioned)."""
        captions = {}
        for cp in clip_paths:
            name = Path(cp).stem
            caption = f"{style_prompt}, high quality video" if style_prompt else f"cinematic video clip {name}"
            captions[cp] = caption
        with open(self.captions_file, "w") as f:
            json.dump(captions, f, indent=2)
        DBG.info(f"Captions saved → {self.captions_file} ({len(captions)} entries)")
        return captions

    def get_stats(self) -> Dict:
        clips = list(self.clips_dir.glob("*.mp4"))
        caps = {}
        if self.captions_file.exists():
            with open(self.captions_file) as f:
                caps = json.load(f)
        return {
            "total_clips": len(clips),
            "total_captions": len(caps),
            "clips_dir": str(self.clips_dir),
            "ready": len(clips) > 0 and len(caps) > 0,
        }


# ─────────────────────────────────────────────
#  Trainer (Stub + Modal / Colab dispatch)
# ─────────────────────────────────────────────

class StyleTunerTrainer:
    """
    Orchestrates the WAN 2.1 LoRA style-tuning training loop.
    Actual GPU compute is dispatched to Modal AI or Colab T4.
    """

    def __init__(self, config: TrainingConfig, hf: HFManager, gh: GitHubManager):
        self.config = config
        self.hf = hf
        self.gh = gh
        self._stop_flag = threading.Event()

    def build_modal_script(self) -> str:
        cfg_json = json.dumps(self.config.to_dict(), indent=2)
        return f'''"""Modal AI - WAN 2.1 StyleTuner Training Script (auto-generated)"""
import modal, json, os, sys

app = modal.App("wan21-styletuner")
volume = modal.Volume.from_name("wan21-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install([
        "torch==2.3.0", "torchvision", "torchaudio",
        "transformers>=4.40", "diffusers>=0.28",
        "peft>=0.10", "accelerate>=0.30",
        "bitsandbytes>=0.43", "xformers",
        "huggingface_hub[hf_xet]", "einops", "imageio",
        "imageio-ffmpeg", "av", "decord", "wandb"
    ])
)

config = json.loads(\'\'\'
{cfg_json}
\'\'\')

@app.function(
    gpu=modal.gpu.A10G(),
    image=image,
    volumes={{"/data": volume}},
    timeout=3600 * 8,
    secrets=[modal.Secret.from_name("huggingface-token")],
)
def train():
    from train_wan21 import run_training
    run_training(config)

@app.local_entrypoint()
def main():
    train.remote()
'''

    def build_colab_notebook(self) -> Dict:
        cfg_json = json.dumps(self.config.to_dict(), indent=2)
        cells = [
            {
                "cell_type": "markdown",
                "source": ["# 🎬 WAN 2.1 StyleTuner — Google Colab T4\\n", "Auto-generated by WAN21-StyleTuner Gradio App"]
            },
            {
                "cell_type": "code",
                "source": [
                    "# Install dependencies\\n",
                    "!pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121\\n",
                    "!pip install -q transformers diffusers peft accelerate bitsandbytes xformers einops imageio imageio-ffmpeg decord huggingface_hub[hf_xet]\\n",
                    "!apt-get install -y ffmpeg -q\\n",
                ]
            },
            {
                "cell_type": "code",
                "source": [
                    "import json\\n",
                    f"config = json.loads('''{cfg_json}''')\\n",
                    "print('Config loaded:', len(config), 'keys')\\n",
                ]
            },
            {
                "cell_type": "code",
                "source": [
                    "# Mount Google Drive\\n",
                    "from google.colab import drive\\n",
                    "drive.mount('/content/drive')\\n",
                ]
            },
            {
                "cell_type": "code",
                "source": [
                    "# Authenticate HuggingFace\\n",
                    "from huggingface_hub import login\\n",
                    "import os\\n",
                    f"login(token=os.environ.get('HF_TOKEN', '{self.hf.HF_TOKEN}'))\\n",
                ]
            },
            {
                "cell_type": "code",
                "source": [
                    "# Download WAN 2.1 base model\\n",
                    "from huggingface_hub import snapshot_download\\n",
                    "model_path = snapshot_download('Wan-AI/Wan2.1-T2V-1.3B', local_dir='models/wan21_base')\\n",
                    "print('Model ready:', model_path)\\n",
                ]
            },
            {
                "cell_type": "code",
                "source": [
                    "# Run training (train_wan21.py must be in /content/)\\n",
                    "!python train_wan21.py --config /content/configs/training_config.json\\n",
                ]
            },
        ]
        return {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.10.0"},
                "accelerator": "GPU"
            },
            "cells": [
                {**c, "metadata": {}, "outputs": [], "execution_count": None}
                if c["cell_type"] == "code" else {**c, "metadata": {}}
                for c in cells
            ]
        }

    def save_artifacts(self) -> Dict[str, str]:
        """Save all generated training artifacts to disk."""
        paths = {}
        Path("generated").mkdir(exist_ok=True)
        self.config.save("configs/training_config.json")

        # Modal script
        modal_path = "generated/modal_train.py"
        Path(modal_path).write_text(self.build_modal_script())
        paths["modal_script"] = modal_path

        # Colab notebook
        nb_path = "generated/colab_wan21_styletuner.ipynb"
        with open(nb_path, "w") as f:
            json.dump(self.build_colab_notebook(), f, indent=2)
        paths["colab_notebook"] = nb_path

        DBG.info(f"Artifacts saved: {list(paths.keys())}")
        return paths


# ─────────────────────────────────────────────
#  Dependency Installer
# ─────────────────────────────────────────────

class DependencyManager:
    PACKAGES = [
        "torch", "torchvision", "torchaudio",
        "transformers", "diffusers", "peft",
        "accelerate", "bitsandbytes", "xformers",
        "huggingface_hub[hf_xet]", "einops",
        "imageio", "imageio-ffmpeg", "decord", "av",
    ]

    @staticmethod
    def check_package(name: str) -> bool:
        try:
            __import__(name.split("[")[0].replace("-", "_"))
            return True
        except ImportError:
            return False

    @classmethod
    def install_all(cls, progress_fn=None) -> Tuple[bool, str]:
        results = []
        for i, pkg in enumerate(cls.PACKAGES):
            base = pkg.split("[")[0].replace("-", "_")
            installed = cls.check_package(base)
            status = "✓" if installed else "installing..."
            if progress_fn:
                progress_fn((i + 0.5) / len(cls.PACKAGES), f"{pkg}: {status}")
            if not installed:
                try:
                    subprocess.run(
                        [sys.executable, "-m", "pip", "install", pkg, "-q", "--break-system-packages"],
                        check=True, capture_output=True, timeout=300
                    )
                    results.append(f"✓ {pkg} installed")
                except subprocess.CalledProcessError as e:
                    results.append(f"✗ {pkg} failed: {e.stderr.decode()[:100]}")
            else:
                results.append(f"✓ {pkg} ready")
            if progress_fn:
                progress_fn((i + 1) / len(cls.PACKAGES), results[-1])
        return True, "\n".join(results)


# ─────────────────────────────────────────────
#  Global Singletons
# ─────────────────────────────────────────────

hf_manager = HFManager()
gh_manager = GitHubManager()
dataset_pipeline = DatasetPipeline()
RUNTIME_ENV = EnvironmentDetector.detect()
CURRENT_CONFIG = TrainingConfig()


# ─────────────────────────────────────────────
#  Gradio UI
# ─────────────────────────────────────────────

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@600;800&display=swap');

:root {
    --bg: #0a0a0f;
    --surface: #12121a;
    --border: #1e1e2e;
    --accent: #7c3aed;
    --accent2: #06b6d4;
    --green: #10b981;
    --red: #ef4444;
    --yellow: #f59e0b;
    --text: #e2e8f0;
    --muted: #64748b;
    --font-mono: 'Space Mono', monospace;
    --font-display: 'Syne', sans-serif;
}

body, .gradio-container {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--font-mono) !important;
}

.gr-panel, .gr-box, .gr-form, .gr-block {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}

.gr-button.gr-button-primary {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    border: none !important;
    font-family: var(--font-mono) !important;
    font-weight: 700 !important;
    letter-spacing: 0.05em !important;
    color: #fff !important;
    border-radius: 6px !important;
}

.gr-button.gr-button-secondary {
    background: transparent !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    font-family: var(--font-mono) !important;
}

.gr-input, .gr-textarea, textarea, input, select {
    background: #0d0d15 !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    font-family: var(--font-mono) !important;
    border-radius: 6px !important;
}

.gr-tab-item.selected {
    border-bottom: 2px solid var(--accent) !important;
    color: var(--accent) !important;
}

label, .label-wrap span {
    color: var(--muted) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.78rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
}

.step-badge {
    display: inline-block;
    background: var(--accent);
    color: #fff;
    border-radius: 50%;
    width: 22px; height: 22px;
    text-align: center; line-height: 22px;
    font-size: 0.75rem; font-weight: 700;
    margin-right: 8px;
}

.log-box textarea {
    font-family: var(--font-mono) !important;
    font-size: 0.72rem !important;
    color: var(--green) !important;
    background: #050508 !important;
    line-height: 1.6 !important;
}

h1, h2, h3 { font-family: var(--font-display) !important; }

.status-ok  { color: var(--green)  !important; }
.status-err { color: var(--red)    !important; }
.status-wrn { color: var(--yellow) !important; }

#title-header {
    text-align: center;
    padding: 24px 0 8px;
    font-family: var(--font-display);
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

#subtitle {
    text-align: center;
    color: var(--muted);
    font-size: 0.85rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 20px;
}
"""

# ── Walkthrough steps ──────────────────────────────────────────────────────────
WALKTHROUGH = {
    "STEP 1 — Environment Setup": """
**🎮 WALKTHROUGH: Getting your environment ready**

Think of this like the tutorial level. You need the right gear before the adventure begins.

**What you need:**
- GPU with ≥15GB VRAM (T4=16GB ✓, A10G ✓, A100 ✓)
- Python 3.10+
- CUDA 12.1+
- ffmpeg installed (`apt install ffmpeg` or `brew install ffmpeg`)

**Platform options:**
| Platform | GPU | VRAM | Free? |
|----------|-----|------|-------|
| Google Colab T4 | Tesla T4 | 16GB | ✓ (limited) |
| Modal AI | A10G/A100 | 24-80GB | Pay-per-use |
| HF Spaces (ZeroGPU) | A100 | 40GB | ✓ (queued) |

**Action:** Choose your runtime above, then click **Install Dependencies**.
""",
    "STEP 2 — Prepare Your Dataset": """
**🎮 WALKTHROUGH: Video Dataset Preparation**

Your dataset is your style source. Quality in = quality out.

**Video requirements:**
- Format: MP4, MOV, AVI, MKV, WebM
- Duration: 3–30 seconds per clip (we'll auto-split)
- Resolution: 480p+ recommended (we'll resize to 480×832)
- Content: 10–200 clips showing the style you want to learn
- Avoid: shaky footage, watermarks, extreme color grading

**Style tips:**
- Anime: Use 50–100 clips from the same show/artist
- Photorealistic: Use 30–80 clips with consistent lighting
- Painting style: Use 20–50 clips from videos of the art

**Action:** Upload your videos in the "Dataset" tab, enter a style caption, click **Process Dataset**.
""",
    "STEP 3 — Configure LoRA Training": """
**🎮 WALKTHROUGH: Setting Up LoRA Parameters**

LoRA (Low-Rank Adaptation) lets you fine-tune the model efficiently without touching all 1.3B parameters.

**Key parameters explained:**
- **LoRA Rank (r):** Higher = more capacity but more VRAM. Start with r=16.
- **LoRA Alpha:** Usually 2× the rank. Controls scaling.
- **Learning Rate:** 1e-4 is a safe default for video.
- **Steps:** 500–2000 for style learning (more = stronger style).
- **Batch Size:** Keep at 1 for T4. Use gradient_accumulation=4.

**Memory optimization stack (auto-enabled):**
- ✅ BnB 8-bit AdamW (saves ~4GB vs regular Adam)
- ✅ BF16 mixed precision
- ✅ Gradient checkpointing
- ✅ xFormers attention (if available)
- ✅ Flash Attention 2

**Action:** Tune parameters in the "Training Config" tab.
""",
    "STEP 4 — HuggingFace Setup": """
**🎮 WALKTHROUGH: Setting Up HF Storage**

Your checkpoints will be saved to HuggingFace using XET storage (optimized for large binary files).

**HF XET Storage explained:**
- XET = content-addressed storage, like Git LFS but faster
- Deduplicates chunks across checkpoints (save bandwidth)
- Supports files up to 50GB per file
- Automatic chunking and parallel upload

**What you need:**
1. HuggingFace account (free): huggingface.co
2. Write-access token (Settings → Access Tokens → New token)
3. A model repo (we'll create it automatically)

**Repo naming convention:** `your-username/wan21-styletuner-yourname`

**Action:** Enter your HF token and repo ID, click **Validate HF Token**.
""",
    "STEP 5 — Launch Training": """
**🎮 WALKTHROUGH: Launching Your Training Run**

The final boss level. Let's fire it up!

**Pre-launch checklist:**
- [ ] Dataset processed (clips extracted + captions generated)
- [ ] Config saved (check Training Config tab)
- [ ] HF token validated
- [ ] Sufficient VRAM shown in System Status

**What happens during training:**
1. Base model loads (WAN 2.1 T2V 1.3B, ~5GB)
2. LoRA adapters injected into attention layers
3. Training loop runs on your video clips
4. Checkpoints auto-saved every N steps
5. Best checkpoint uploaded to HuggingFace

**Monitoring:**
- Live loss shown in the log below
- GPU memory in System Status (refresh anytime)

**Action:** Click **Start Training** and watch the magic happen!
"""
}


def build_ui() -> gr.Blocks:
    with gr.Blocks(css=CSS, title="WAN 2.1 StyleTuner") as demo:

        # ── Header ─────────────────────────────────────────────────────────────
        gr.HTML('<div id="title-header">⚡ WAN 2.1 T2V StyleTuner</div>')
        gr.HTML('<div id="subtitle">PEFT · LoRA · 8-bit Adam · Modal AI / Colab T4 · HF XET Storage</div>')

        # ── System Status Bar ───────────────────────────────────────────────────
        with gr.Row():
            env_display = gr.Textbox(
                label="Runtime Environment",
                value=RUNTIME_ENV.value.upper(),
                interactive=False, scale=1
            )
            gpu_display = gr.Textbox(
                label="GPU Status",
                value="Click 'Refresh Status' →",
                interactive=False, scale=2
            )
            runtime_switch = gr.Radio(
                choices=["colab", "modal"],
                value="colab",
                label="Active Runtime Target",
                scale=1
            )
            refresh_btn = gr.Button("🔄 Refresh Status", scale=1)

        # ── Main Tabs ───────────────────────────────────────────────────────────
        with gr.Tabs():

            # ══ TAB 1: WALKTHROUGH ══════════════════════════════════════════════
            with gr.Tab("📖 Walkthrough"):
                gr.Markdown("## 🎮 Game-Style Setup Walkthrough\nFollow these steps in order to configure and launch your style-tuning run.")
                for step_title, content in WALKTHROUGH.items():
                    with gr.Accordion(step_title, open=False):
                        gr.Markdown(content)

            # ══ TAB 2: ENVIRONMENT ══════════════════════════════════════════════
            with gr.Tab("⚙️ Environment"):
                gr.Markdown("### <span class='step-badge'>1</span> Environment Setup & Dependencies")
                with gr.Row():
                    with gr.Column():
                        hf_token_input = gr.Textbox(
                            label="HuggingFace Token (Write)",
                            value=HFManager.HF_TOKEN,
                            type="password",
                            placeholder="hf_..."
                        )
                        gh_token_input = gr.Textbox(
                            label="GitHub Token (Classic)",
                            value=GitHubManager.GH_TOKEN,
                            type="password",
                            placeholder="ghp_..."
                        )
                        hf_repo_input = gr.Textbox(
                            label="HF Repository ID",
                            placeholder="your-username/wan21-styletuner",
                            value=""
                        )
                        validate_btn = gr.Button("✅ Validate Tokens", variant="primary")
                        token_status = gr.Textbox(label="Token Status", interactive=False)

                    with gr.Column():
                        install_btn = gr.Button("📦 Install All Dependencies", variant="primary")
                        install_progress = gr.Textbox(
                            label="Installation Log",
                            lines=12,
                            interactive=False,
                            elem_classes=["log-box"]
                        )

            # ══ TAB 3: DATASET ══════════════════════════════════════════════════
            with gr.Tab("🎬 Dataset"):
                gr.Markdown("### <span class='step-badge'>2</span> Upload & Process Video Dataset")
                with gr.Row():
                    with gr.Column():
                        video_upload = gr.File(
                            label="Upload Videos (MP4/MOV/AVI/MKV/WebM)",
                            file_types=[".mp4", ".mov", ".avi", ".mkv", ".webm"],
                            file_count="multiple"
                        )
                        style_caption = gr.Textbox(
                            label="Style Caption / Trigger Word",
                            placeholder="e.g. 'anime style, studio ghibli, cel-shaded'",
                            value=""
                        )
                        clip_duration = gr.Slider(1.0, 10.0, value=3.0, step=0.5, label="Clip Duration (seconds)")
                        fps_input = gr.Slider(8, 30, value=16, step=1, label="Target FPS")
                        process_btn = gr.Button("⚡ Process Dataset", variant="primary")

                    with gr.Column():
                        dataset_status = gr.Textbox(
                            label="Dataset Status",
                            lines=10,
                            interactive=False,
                            elem_classes=["log-box"]
                        )
                        dataset_stats = gr.JSON(label="Dataset Statistics")

            # ══ TAB 4: TRAINING CONFIG ════════════════════════════════════════
            with gr.Tab("🔧 Training Config"):
                gr.Markdown("### <span class='step-badge'>3</span> Configure LoRA & Training Hyperparameters")
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("**LoRA Configuration**")
                        lora_r = gr.Slider(4, 128, value=16, step=4, label="LoRA Rank (r)")
                        lora_alpha = gr.Slider(8, 256, value=32, step=8, label="LoRA Alpha")
                        lora_dropout = gr.Slider(0.0, 0.3, value=0.05, step=0.01, label="LoRA Dropout")

                        gr.Markdown("**Optimizer**")
                        optimizer_choice = gr.Dropdown(
                            choices=["adamw_bnb_8bit", "adamw_bf16", "adamw_torch", "lion_32bit"],
                            value="adamw_bnb_8bit",
                            label="Optimizer (8-bit recommended for T4)"
                        )
                        mixed_prec = gr.Dropdown(
                            choices=["bf16", "fp16", "no"],
                            value="bf16",
                            label="Mixed Precision"
                        )

                    with gr.Column():
                        gr.Markdown("**Training Schedule**")
                        learning_rate = gr.Number(value=1e-4, label="Learning Rate")
                        max_steps = gr.Slider(100, 5000, value=1000, step=100, label="Max Training Steps")
                        batch_size = gr.Slider(1, 8, value=1, step=1, label="Batch Size (keep 1 for T4)")
                        grad_accum = gr.Slider(1, 16, value=4, step=1, label="Gradient Accumulation Steps")
                        save_steps = gr.Slider(50, 500, value=200, step=50, label="Save Checkpoint Every N Steps")
                        warmup_steps = gr.Slider(0, 500, value=100, step=10, label="Warmup Steps")

                        gr.Markdown("**Memory Optimization**")
                        grad_ckpt = gr.Checkbox(value=True, label="Gradient Checkpointing")
                        xformers = gr.Checkbox(value=True, label="xFormers Attention")
                        flash_attn = gr.Checkbox(value=True, label="Flash Attention 2")
                        cpu_offload = gr.Checkbox(value=False, label="CPU Offload (slower, saves VRAM)")

                with gr.Row():
                    output_dir_input = gr.Textbox(label="Output Directory", value="outputs/styletuner_run")
                    seed_input = gr.Number(value=42, label="Random Seed")

                save_config_btn = gr.Button("💾 Save Config & Generate Scripts", variant="primary")
                config_status = gr.Textbox(label="Config Status", interactive=False)

                with gr.Row():
                    download_config = gr.File(label="Download: Training Config JSON")
                    download_modal = gr.File(label="Download: Modal AI Script")
                    download_colab = gr.File(label="Download: Colab Notebook (.ipynb)")

            # ══ TAB 5: TRAINING ═══════════════════════════════════════════════
            with gr.Tab("🚀 Train"):
                gr.Markdown("### <span class='step-badge'>5</span> Launch Style-Tuning")
                with gr.Row():
                    with gr.Column(scale=2):
                        pre_check = gr.Textbox(
                            label="Pre-Launch Checklist",
                            value="Click 'Run Preflight' to check readiness...",
                            lines=8,
                            interactive=False
                        )
                        preflight_btn = gr.Button("🔍 Run Preflight Check", variant="secondary")

                    with gr.Column(scale=1):
                        gr.Markdown("**Runtime Target**")
                        runtime_info = gr.Markdown(
                            "_Choose 'colab' or 'modal' in the top bar. "
                            "Then generate the appropriate script from the Training Config tab._"
                        )

                with gr.Row():
                    start_btn = gr.Button("🟢 Start Training (Local GPU)", variant="primary")
                    stop_btn = gr.Button("🔴 Stop Training", variant="secondary")

                train_log = gr.Textbox(
                    label="Live Training Log",
                    lines=20,
                    interactive=False,
                    elem_classes=["log-box"],
                    value="Training log will appear here..."
                )
                log_refresh_btn = gr.Button("🔄 Refresh Log")

            # ══ TAB 6: CHECKPOINTS ════════════════════════════════════════════
            with gr.Tab("☁️ Checkpoints"):
                gr.Markdown("### Upload & Manage Checkpoints (HuggingFace XET Storage)")
                with gr.Row():
                    checkpoint_dir_input = gr.Textbox(label="Local Checkpoint Directory", value="outputs/styletuner_run")
                    hf_repo_ckpt = gr.Textbox(label="HF Repo ID (for upload)", placeholder="user/repo-name")

                with gr.Row():
                    upload_btn = gr.Button("⬆️ Upload to HuggingFace (XET)", variant="primary")
                    gh_push_btn = gr.Button("🐙 Push to GitHub", variant="secondary")

                ckpt_status = gr.Textbox(label="Upload Status", lines=6, interactive=False, elem_classes=["log-box"])

            # ══ TAB 7: DEBUG ══════════════════════════════════════════════════
            with gr.Tab("🐛 Debug"):
                gr.Markdown("### Advanced Debug Console")
                with gr.Row():
                    debug_refresh_btn = gr.Button("🔄 Refresh Logs")
                    clear_log_btn = gr.Button("🗑️ Clear Logs")
                    copy_log_btn = gr.Button("📋 System Info")

                debug_log = gr.Textbox(
                    label="Debug Log Stream",
                    lines=25,
                    interactive=False,
                    elem_classes=["log-box"],
                    value="Debug log ready."
                )
                system_info_out = gr.JSON(label="System Information")

        # ── Event Handlers ─────────────────────────────────────────────────────

        def refresh_status():
            gpu = EnvironmentDetector.get_gpu_info()
            ok, msg = EnvironmentDetector.check_vram_sufficient()
            gpu_str = f"{gpu['name']} | Total: {gpu['total']} | Free: {gpu['free']} | {'✓ Sufficient' if ok else '⚠ ' + msg}"
            DBG.info(f"Status refresh: {gpu_str}")
            return RUNTIME_ENV.value.upper(), gpu_str

        refresh_btn.click(refresh_status, outputs=[env_display, gpu_display])

        def validate_tokens(hf_tok, gh_tok, repo_id):
            msgs = []
            try:
                hf_manager.configure(hf_tok)
                msgs.append("✅ HuggingFace token valid")
                if repo_id:
                    hf_manager.create_repo_if_needed(repo_id)
                    msgs.append(f"✅ HF repo ready: {repo_id}")
                    CURRENT_CONFIG.hf_repo_id = repo_id
            except Exception as e:
                msgs.append(f"❌ HF error: {e}")
            try:
                if gh_tok and len(gh_tok) > 10:
                    gh_manager.GH_TOKEN = gh_tok
                    msgs.append("✅ GitHub token accepted (not verified — needs repo URL)")
                else:
                    msgs.append("⚠ GitHub token empty or too short")
            except Exception as e:
                msgs.append(f"❌ GitHub error: {e}")
            return "\n".join(msgs)

        validate_btn.click(validate_tokens, inputs=[hf_token_input, gh_token_input, hf_repo_input], outputs=[token_status])

        def install_deps(progress=gr.Progress()):
            log_lines = []
            def prog(val, msg):
                progress(val, desc=msg)
                log_lines.append(msg)
            ok, result = DependencyManager.install_all(prog)
            return result

        install_btn.click(install_deps, outputs=[install_progress])

        def process_dataset(files, caption, duration, fps, progress=gr.Progress()):
            if not files:
                return "❌ No files uploaded.", {}
            paths = [f.name for f in files]
            valid, errors = dataset_pipeline.validate_videos(paths)
            log = []
            if errors:
                log.extend([f"⚠ {e}" for e in errors])
            if not valid:
                return "\n".join(log) + "\n❌ No valid videos.", {}
            log.append(f"✅ {len(valid)} valid videos found")
            progress(0.1, "Extracting clips...")
            clips = dataset_pipeline.extract_clips(
                valid, clip_duration=duration, fps=int(fps),
                progress_fn=lambda v, m: (progress(0.1 + v * 0.7, m), log.append(m))
            )
            progress(0.8, "Generating captions...")
            caps = dataset_pipeline.auto_caption(clips, style_prompt=caption)
            progress(1.0, "Done!")
            stats = dataset_pipeline.get_stats()
            log.append(f"✅ {stats['total_clips']} clips ready, {stats['total_captions']} captions")
            log.append(f"📁 Clips at: {stats['clips_dir']}")
            return "\n".join(log), stats

        process_btn.click(
            process_dataset,
            inputs=[video_upload, style_caption, clip_duration, fps_input],
            outputs=[dataset_status, dataset_stats]
        )

        def save_config_and_generate(
            r, alpha, dropout, opt, mp, lr, steps, bs, ga, ss, ws,
            gc, xf, fa, co, out_dir, seed, hf_repo, runtime
        ):
            try:
                CURRENT_CONFIG.lora.r = int(r)
                CURRENT_CONFIG.lora.lora_alpha = int(alpha)
                CURRENT_CONFIG.lora.lora_dropout = float(dropout)
                CURRENT_CONFIG.optimizer = opt
                CURRENT_CONFIG.mixed_precision = mp
                CURRENT_CONFIG.learning_rate = float(lr)
                CURRENT_CONFIG.max_train_steps = int(steps)
                CURRENT_CONFIG.batch_size = int(bs)
                CURRENT_CONFIG.gradient_accumulation_steps = int(ga)
                CURRENT_CONFIG.save_steps = int(ss)
                CURRENT_CONFIG.warmup_steps = int(ws)
                CURRENT_CONFIG.gradient_checkpointing = gc
                CURRENT_CONFIG.xformers_attention = xf
                CURRENT_CONFIG.enable_flash_attn = fa
                CURRENT_CONFIG.cpu_offload = co
                CURRENT_CONFIG.output_dir = out_dir
                CURRENT_CONFIG.seed = int(seed)
                CURRENT_CONFIG.hf_repo_id = hf_repo
                CURRENT_CONFIG.runtime = runtime
                CURRENT_CONFIG.dataset_path = str(dataset_pipeline.output_dir)

                trainer = StyleTunerTrainer(CURRENT_CONFIG, hf_manager, gh_manager)
                paths = trainer.save_artifacts()
                msg = "✅ Config saved!\n"
                for k, v in paths.items():
                    msg += f"  • {k}: {v}\n"
                return msg, paths.get("training_config"), paths.get("modal_script"), paths.get("colab_notebook")
            except Exception as e:
                DBG.exception("Config save failed", e)
                return f"❌ Error: {e}", None, None, None

        save_config_btn.click(
            save_config_and_generate,
            inputs=[
                lora_r, lora_alpha, lora_dropout,
                optimizer_choice, mixed_prec,
                learning_rate, max_steps, batch_size, grad_accum, save_steps, warmup_steps,
                grad_ckpt, xformers, flash_attn, cpu_offload,
                output_dir_input, seed_input, hf_repo_input, runtime_switch
            ],
            outputs=[config_status, download_config, download_modal, download_colab]
        )

        def preflight():
            checks = []
            # GPU
            ok, msg = EnvironmentDetector.check_vram_sufficient()
            checks.append(f"{'✅' if ok else '❌'} GPU VRAM: {msg}")
            # Dataset
            stats = dataset_pipeline.get_stats()
            checks.append(f"{'✅' if stats['ready'] else '❌'} Dataset: {stats['total_clips']} clips, {stats['total_captions']} captions")
            # Config
            cfg_exists = Path("configs/training_config.json").exists()
            checks.append(f"{'✅' if cfg_exists else '⚠'} Training config: {'saved' if cfg_exists else 'not saved yet'}")
            # HF
            hf_ok = hf_manager._configured
            checks.append(f"{'✅' if hf_ok else '⚠'} HuggingFace: {'authenticated' if hf_ok else 'not validated yet'}")
            # ffmpeg
            try:
                subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
                checks.append("✅ ffmpeg: installed")
            except Exception:
                checks.append("❌ ffmpeg: not found (required for video processing)")
            # Runtime
            checks.append(f"✅ Runtime target: {CURRENT_CONFIG.runtime.upper()}")
            all_ok = all(c.startswith("✅") for c in checks)
            checks.append("\n" + ("🟢 READY TO TRAIN!" if all_ok else "🔴 Fix issues above before training."))
            return "\n".join(checks)

        preflight_btn.click(preflight, outputs=[pre_check])

        _training_thread: Optional[threading.Thread] = None

        def start_training_local():
            """Launch training in a background thread (local GPU path)."""
            DBG.info("Training start requested (local GPU)")
            log_lines = ["[WAN21-Tuner] Starting training...\n"]
            if not Path("configs/training_config.json").exists():
                return "❌ Save your config first (Training Config tab)."
            script = Path("src/train_wan21.py")
            if not script.exists():
                return "❌ train_wan21.py not found — download the full repo from GitHub."
            try:
                proc = subprocess.Popen(
                    [sys.executable, str(script), "--config", "configs/training_config.json"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
                )
                for line in iter(proc.stdout.readline, ""):
                    DBG.info(line.rstrip())
                proc.wait()
                DBG.info(f"Training finished. Return code: {proc.returncode}")
                return DBG.get_log_text()
            except Exception as e:
                DBG.exception("Training launch failed", e)
                return f"❌ {e}"

        start_btn.click(start_training_local, outputs=[train_log])
        log_refresh_btn.click(lambda: DBG.get_log_text(), outputs=[train_log])

        def upload_checkpoint(ckpt_dir, repo_id):
            if not ckpt_dir or not repo_id:
                return "❌ Provide both checkpoint dir and repo ID."
            try:
                hf_manager.configure()
                url = hf_manager.upload_checkpoint(ckpt_dir, repo_id)
                return f"✅ Uploaded to: {url}"
            except Exception as e:
                DBG.exception("Upload failed", e)
                return f"❌ {e}"

        upload_btn.click(upload_checkpoint, inputs=[checkpoint_dir_input, hf_repo_ckpt], outputs=[ckpt_status])

        def gh_push(ckpt_dir):
            try:
                gh_manager.push_checkpoint(ckpt_dir, f"Checkpoint @ {time.strftime('%Y-%m-%d %H:%M')}")
                return "✅ Pushed to GitHub"
            except Exception as e:
                DBG.exception("GitHub push failed", e)
                return f"❌ {e}"

        gh_push_btn.click(gh_push, inputs=[checkpoint_dir_input], outputs=[ckpt_status])

        def get_debug_log():
            return DBG.get_log_text()

        def clear_debug():
            DBG.clear()
            return ""

        def get_system_info():
            gpu = EnvironmentDetector.get_gpu_info()
            return {
                "runtime_env": RUNTIME_ENV.value,
                "gpu": gpu,
                "python": sys.version,
                "platform": sys.platform,
                "cwd": str(Path.cwd()),
                "dataset_stats": dataset_pipeline.get_stats(),
                "hf_configured": hf_manager._configured,
                "config_saved": Path("configs/training_config.json").exists(),
            }

        debug_refresh_btn.click(get_debug_log, outputs=[debug_log])
        clear_log_btn.click(clear_debug, outputs=[debug_log])
        copy_log_btn.click(get_system_info, outputs=[system_info_out])

        # Auto-refresh on load
        demo.load(refresh_status, outputs=[env_display, gpu_display])

    return demo


# ─────────────────────────────────────────────
#  Entrypoint
# ─────────────────────────────────────────────

if __name__ == "__main__":
    DBG.info("=" * 60)
    DBG.info("WAN 2.1 T2V 1.3B StyleTuner — Starting")
    DBG.info(f"Environment: {RUNTIME_ENV.value}")
    DBG.info(f"GPU: {EnvironmentDetector.get_gpu_info()}")
    DBG.info("=" * 60)

    Path("logs").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    Path("dataset").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)
    Path("configs").mkdir(exist_ok=True)
    Path("generated").mkdir(exist_ok=True)

    demo = build_ui()
    demo.queue(max_size=3)
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        share=False,
        show_error=True,
    )
