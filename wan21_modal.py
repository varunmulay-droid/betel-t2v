"""
wan21_modal.py
==============
WAN 2.1 T2V 14B — Modal AI GPU Backend
Drop-in replacement for the ComfyUI Colab notebook.

Runs the FULL pipeline on Modal A10G/A100 GPU:
  → Downloads GGUF model + encoders/VAE into a persistent Modal volume
  → Runs ComfyUI inference remotely
  → Downloads the generated MP4/WebM back to your local machine / Colab

USAGE (Colab or local terminal):
─────────────────────────────────────────────────
  # Install once
  !pip install modal requests

  # Set your Modal token (get at modal.com → Settings → API Tokens)
  !modal token set --token-id ak-xxx --token-secret as-xxx

  # Run inference
  !python wan21_modal.py

  # Or import and call from a notebook cell:
  from wan21_modal import generate_video
  generate_video(positive_prompt="a fox running in winter snow")
─────────────────────────────────────────────────
"""

import os
import sys
import gc
import time
import json
import random
import subprocess
from pathlib import Path
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG — edit these
# ─────────────────────────────────────────────────────────────────────────────

MODAL_TOKEN_ID     = os.environ.get("MODAL_TOKEN_ID",     "")   # ak-...
MODAL_TOKEN_SECRET = os.environ.get("MODAL_TOKEN_SECRET", "")   # as-...

# GPU to use on Modal
# Options: "A10G" ($0.89/hr, 24GB) | "A100" ($2.78/hr, 40GB) | "T4" ($0.46/hr, 16GB)
GPU_TIER           = os.environ.get("MODAL_GPU", "A10G")

# Use Q6_K quantisation (better quality, needs more VRAM) or Q5_0 (faster, less VRAM)
# A10G (24GB): can handle Q5_0 comfortably; Q6_K may be tight with 14B
# A100 (40GB): handles Q6_K easily
USE_Q6             = False

# Local output directory
LOCAL_OUTPUT_DIR   = os.environ.get("OUTPUT_DIR", "./wan21_output")

# ─────────────────────────────────────────────────────────────────────────────
# Modal App Definition
# ─────────────────────────────────────────────────────────────────────────────

try:
    import modal
except ImportError:
    print("Installing modal...")
    subprocess.run([sys.executable, "-m", "pip", "install", "modal", "-q"], check=True)
    import modal

app    = modal.App("wan21-t2v")
volume = modal.Volume.from_name("wan21-comfy-data", create_if_missing=True)

# GPU map
_GPU_MAP = {
    "A10G":   modal.gpu.A10G(),
    "A100":   modal.gpu.A100(size="40GB"),
    "A100_80":modal.gpu.A100(size="80GB"),
    "H100":   modal.gpu.H100(),
    "T4":     modal.gpu.T4(),
}
_GPU = _GPU_MAP.get(GPU_TIER, modal.gpu.A10G())

# Container image: PyTorch + ComfyUI deps
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(["git", "ffmpeg", "aria2", "libgl1", "libglib2.0-0"])
    .pip_install([
        "torch==2.6.0",
        "torchvision==0.21.0",
        "--index-url", "https://download.pytorch.org/whl/cu124",
    ])
    .pip_install([
        "torchsde", "einops",
        "diffusers", "accelerate",
        "xformers==0.0.29.post2",
        "av", "imageio", "imageio-ffmpeg",
        "numpy", "Pillow", "requests",
        "aiohttp", "yarl", "aiofiles",
        "scipy", "tqdm", "psutil",
        "safetensors", "gguf",
        "kornia", "spandrel",
        "huggingface_hub",
    ])
    .run_commands(
        "git clone https://github.com/Isi-dev/ComfyUI /opt/ComfyUI",
        "cd /opt/ComfyUI/custom_nodes && git clone https://github.com/Isi-dev/ComfyUI_GGUF.git",
        "cd /opt/ComfyUI/custom_nodes/ComfyUI_GGUF && pip install -r requirements.txt",
    )
)


# ─────────────────────────────────────────────────────────────────────────────
# Model Download Function (run once, cached in volume)
# ─────────────────────────────────────────────────────────────────────────────

@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=3600,
)
def download_models(use_q6: bool = False):
    """Download WAN 2.1 GGUF weights + encoders/VAE into the Modal volume."""
    import subprocess
    from pathlib import Path

    unet_dir    = Path("/data/models/unet")
    te_dir      = Path("/data/models/text_encoders")
    vae_dir     = Path("/data/models/vae")
    for d in [unet_dir, te_dir, vae_dir]:
        d.mkdir(parents=True, exist_ok=True)

    def aria2c(url: str, out_dir: str, out_name: str):
        dest = Path(out_dir) / out_name
        if dest.exists() and dest.stat().st_size > 1_000_000:
            print(f"  ✓ Already downloaded: {out_name}")
            return
        print(f"  ↓ Downloading {out_name} ...")
        subprocess.run([
            "aria2c", "--console-log-level=error",
            "-c", "-x", "16", "-s", "16", "-k", "1M",
            url, "-d", str(out_dir), "-o", out_name,
        ], check=True)
        print(f"  ✓ Done: {out_name}")

    # UNET (GGUF)
    base = "https://huggingface.co/city96/Wan2.1-T2V-14B-gguf/resolve/main"
    if use_q6:
        aria2c(f"{base}/wan2.1-t2v-14b-Q6_K.gguf",  str(unet_dir), "wan2.1-t2v-14b-Q6_K.gguf")
    else:
        aria2c(f"{base}/wan2.1-t2v-14b-Q5_0.gguf",  str(unet_dir), "wan2.1-t2v-14b-Q5_0.gguf")

    # Text encoder + VAE
    comfy_base = "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files"
    aria2c(
        f"{comfy_base}/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        str(te_dir), "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    )
    aria2c(
        f"{comfy_base}/vae/wan_2.1_vae.safetensors",
        str(vae_dir), "wan_2.1_vae.safetensors",
    )

    volume.commit()
    print("\n✅ All models downloaded and committed to volume.")
    return {"unet_dir": str(unet_dir), "te_dir": str(te_dir), "vae_dir": str(vae_dir)}


# ─────────────────────────────────────────────────────────────────────────────
# Inference Function
# ─────────────────────────────────────────────────────────────────────────────

@app.function(
    gpu=_GPU,
    image=image,
    volumes={"/data": volume},
    timeout=3600,
    memory=32768,
)
def run_inference(
    positive_prompt:  str   = "a fox moving quickly in a beautiful winter scenery",
    negative_prompt:  str   = "低质量，模糊，静止，字幕，丑陋，残缺，多余手指，畸形",
    width:            int   = 832,
    height:           int   = 480,
    seed:             int   = -1,
    steps:            int   = 30,
    cfg_scale:        float = 1.0,
    sampler_name:     str   = "uni_pc",
    scheduler:        str   = "simple",
    frames:           int   = 33,
    fps:              int   = 16,
    output_format:    str   = "mp4",   # "mp4" | "webm"
    use_q6:           bool  = False,
) -> bytes:
    """
    Run WAN 2.1 T2V inference on Modal GPU.
    Returns raw video bytes (MP4 or WebM).
    """
    import sys
    import gc
    import os
    import torch
    import numpy as np
    import imageio
    from pathlib import Path

    sys.path.insert(0, "/opt/ComfyUI")
    os.makedirs("/data/output", exist_ok=True)

    # Symlink model dirs so ComfyUI finds them
    comfy_models = Path("/opt/ComfyUI/models")
    for sub in ["unet", "text_encoders", "vae"]:
        link = comfy_models / sub
        src  = Path(f"/data/models/{sub}")
        src.mkdir(parents=True, exist_ok=True)
        if link.exists() or link.is_symlink():
            link.unlink() if link.is_symlink() else None
        link.symlink_to(src)

    # ── Verify models exist ────────────────────────────────────────────────────
    gguf_name = "wan2.1-t2v-14b-Q6_K.gguf" if use_q6 else "wan2.1-t2v-14b-Q5_0.gguf"
    gguf_path = Path(f"/data/models/unet/{gguf_name}")
    te_path   = Path("/data/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors")
    vae_path  = Path("/data/models/vae/wan_2.1_vae.safetensors")

    missing = [str(p) for p in [gguf_path, te_path, vae_path] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Models not downloaded yet. Run download_models() first.\nMissing: {missing}"
        )

    print(f"[WAN21] GPU: {torch.cuda.get_device_name(0)} | "
          f"VRAM: {torch.cuda.get_device_properties(0).total_memory // 1024**3}GB")
    print(f"[WAN21] Model: {gguf_name} | {frames} frames @ {fps}fps | {width}x{height}")

    # ── Resolve seed ───────────────────────────────────────────────────────────
    import random as _random
    actual_seed = seed if seed >= 0 else _random.randint(0, 2**32 - 1)
    print(f"[WAN21] Seed: {actual_seed}")

    # ── Import ComfyUI nodes ───────────────────────────────────────────────────
    from nodes import CLIPTextEncode, VAEDecode, KSampler, CLIPLoader, VAELoader
    from custom_nodes.ComfyUI_GGUF.nodes import UnetLoaderGGUF
    from comfy_extras.nodes_hunyuan import EmptyHunyuanLatentVideo

    def _clear():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    with torch.inference_mode():

        # 1. Text encoder
        print("[WAN21] Loading text encoder...")
        clip_loader   = CLIPLoader()
        clip          = clip_loader.load_clip(
            "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "wan", "default"
        )[0]
        pos_cond  = CLIPTextEncode().encode(clip, positive_prompt)[0]
        neg_cond  = CLIPTextEncode().encode(clip, negative_prompt)[0]
        del clip;  _clear()

        # 2. Empty latent
        empty_latent = EmptyHunyuanLatentVideo().generate(width, height, frames, 1)[0]

        # 3. Load UNET (GGUF)
        print("[WAN21] Loading GGUF UNET...")
        model = UnetLoaderGGUF().load_unet(gguf_name)[0]

        # 4. Sampling
        print(f"[WAN21] Sampling: {steps} steps, CFG={cfg_scale}, "
              f"sampler={sampler_name}, scheduler={scheduler}")
        sampled = KSampler().sample(
            model=model, seed=actual_seed,
            steps=steps, cfg=cfg_scale,
            sampler_name=sampler_name, scheduler=scheduler,
            positive=pos_cond, negative=neg_cond,
            latent_image=empty_latent,
        )[0]
        del model;  _clear()

        # 5. VAE decode
        print("[WAN21] Loading VAE + decoding...")
        vae     = VAELoader().load_vae("wan_2.1_vae.safetensors")[0]
        decoded = VAEDecode().decode(vae, sampled)[0]
        del vae, sampled;  _clear()

        # 6. Save to disk inside Modal
        ts         = int(time.time())
        out_name   = f"wan21_{ts}.{output_format}"
        out_path   = f"/data/output/{out_name}"

        frames_np = [(img.cpu().numpy() * 255).astype("uint8") for img in decoded]
        del decoded; _clear()

        if output_format == "webm":
            print("[WAN21] Encoding WebM...")
            with imageio.get_writer(
                out_path, format="FFMPEG", mode="I",
                fps=fps, codec="vp9",
                output_params=["-crf", "32"],
            ) as writer:
                for f in frames_np:
                    writer.append_data(f)
        else:
            print("[WAN21] Encoding MP4...")
            with imageio.get_writer(out_path, fps=fps) as writer:
                for f in frames_np:
                    writer.append_data(f)

        volume.commit()
        print(f"[WAN21] ✅ Saved: {out_path}")

        # Return raw bytes so caller can save locally
        with open(out_path, "rb") as fh:
            return fh.read()


# ─────────────────────────────────────────────────────────────────────────────
# Local helper: save bytes + display in Colab
# ─────────────────────────────────────────────────────────────────────────────

def _save_locally(video_bytes: bytes, output_format: str, prefix: str = "wan21") -> str:
    Path(LOCAL_OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    ts   = int(time.time())
    path = str(Path(LOCAL_OUTPUT_DIR) / f"{prefix}_{ts}.{output_format}")
    with open(path, "wb") as fh:
        fh.write(video_bytes)
    print(f"✅ Video saved locally: {path}  ({len(video_bytes)//1024}KB)")
    return path


def _display_in_colab(path: str, output_format: str):
    """Display the generated video inline in a Colab/Jupyter notebook."""
    try:
        from IPython.display import HTML, display as ipy_display
        from base64 import b64encode
        data = open(path, "rb").read()
        mime = "video/webm" if output_format == "webm" else "video/mp4"
        url  = f"data:{mime};base64," + b64encode(data).decode()
        ipy_display(HTML(f"""
        <video width="640" controls autoplay loop muted playsinline>
            <source src="{url}" type="{mime}">
            Your browser does not support HTML5 video.
        </video>
        <p style="font-family:monospace;font-size:12px;color:#888">{path}</p>
        """))
    except ImportError:
        pass   # not in a notebook


def _setup_modal_token(token_id: str, token_secret: str):
    """Configure Modal credentials at runtime."""
    if token_id and token_secret:
        os.environ["MODAL_TOKEN_ID"]     = token_id
        os.environ["MODAL_TOKEN_SECRET"] = token_secret
        try:
            subprocess.run(
                ["modal", "token", "set",
                 "--token-id", token_id, "--token-secret", token_secret],
                check=True, capture_output=True,
            )
        except Exception:
            # Fallback: write config.toml
            cfg_dir = Path.home() / ".modal"
            cfg_dir.mkdir(exist_ok=True)
            (cfg_dir / "config.toml").write_text(
                f'[default]\ntoken_id = "{token_id}"\ntoken_secret = "{token_secret}"\n'
            )


# ─────────────────────────────────────────────────────────────────────────────
# Public API — mirrors the original generate_video() signature exactly
# ─────────────────────────────────────────────────────────────────────────────

def generate_video(
    positive_prompt: str   = "a fox moving quickly in a beautiful winter scenery nature trees mountains daytime tracking camera",
    negative_prompt: str   = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
    width:           int   = 832,
    height:          int   = 480,
    seed:            int   = -1,        # -1 = random
    steps:           int   = 30,
    cfg_scale:       float = 1.0,
    sampler_name:    str   = "uni_pc",
    scheduler:       str   = "simple",
    frames:          int   = 33,
    fps:             int   = 16,
    output_format:   str   = "mp4",
    # Modal-specific
    gpu_tier:        str   = GPU_TIER,
    use_q6:          bool  = USE_Q6,
    modal_token_id:  str   = MODAL_TOKEN_ID,
    modal_token_secret: str = MODAL_TOKEN_SECRET,
    auto_download_models: bool = True,
    display_result:  bool  = True,
) -> str:
    """
    Generate a video with WAN 2.1 T2V 14B running on Modal GPU.

    Identical call signature to the original ComfyUI Colab generate_video(),
    plus a few Modal-specific kwargs.

    Returns:
        str: local path to the saved video file
    """

    # ── Setup Modal credentials ────────────────────────────────────────────────
    if modal_token_id and modal_token_secret:
        _setup_modal_token(modal_token_id, modal_token_secret)

    print(f"\n{'='*55}")
    print(f"  WAN 2.1 T2V — Modal AI ({gpu_tier})")
    print(f"  Prompt : {positive_prompt[:60]}...")
    print(f"  Size   : {width}x{height} | {frames}f @ {fps}fps | {steps} steps")
    print(f"  Model  : {'Q6_K' if use_q6 else 'Q5_0'} GGUF")
    print(f"{'='*55}\n")

    # ── Optionally pre-download models ────────────────────────────────────────
    if auto_download_models:
        with app.run():
            print("📥 Checking / downloading models (skipped if already cached)...")
            result = download_models.remote(use_q6=use_q6)
            print(f"   Models: {result}")

    # ── Run inference ─────────────────────────────────────────────────────────
    t0 = time.time()
    with app.run():
        print("🚀 Submitting inference job to Modal...")
        video_bytes = run_inference.remote(
            positive_prompt=positive_prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            seed=seed,
            steps=steps,
            cfg_scale=cfg_scale,
            sampler_name=sampler_name,
            scheduler=scheduler,
            frames=frames,
            fps=fps,
            output_format=output_format,
            use_q6=use_q6,
        )

    elapsed = time.time() - t0
    print(f"\n✅ Inference done in {elapsed:.1f}s  ({elapsed/60:.1f} min)")

    # ── Save locally ──────────────────────────────────────────────────────────
    out_path = _save_locally(video_bytes, output_format)

    # ── Display in Colab / Jupyter ────────────────────────────────────────────
    if display_result:
        _display_in_colab(out_path, output_format)

    return out_path


def clear_memory():
    """No-op shim — memory is managed inside Modal container."""
    pass


# ─────────────────────────────────────────────────────────────────────────────
# CLI entrypoint (modal run wan21_modal.py)
# ─────────────────────────────────────────────────────────────────────────────

@app.local_entrypoint()
def main(
    prompt:   str   = "a fox running through a snowy forest, cinematic tracking shot",
    width:    int   = 832,
    height:   int   = 480,
    frames:   int   = 33,
    fps:      int   = 16,
    steps:    int   = 30,
    cfg:      float = 1.0,
    seed:     int   = -1,
    format:   str   = "mp4",
    gpu:      str   = GPU_TIER,
    q6:       bool  = USE_Q6,
    download: bool  = True,
):
    """
    CLI usage:
        modal run wan21_modal.py
        modal run wan21_modal.py --prompt "cyberpunk city night" --steps 25 --gpu A100
        modal run wan21_modal.py --frames 48 --fps 24 --format webm --q6
        modal run wan21_modal.py --download False   (skip model download if already cached)
    """

    if download:
        print("📥 Checking / downloading models...")
        result = download_models.remote(use_q6=q6)
        print(f"   {result}")

    print(f"\n🚀 Running inference on {gpu}...")
    t0 = time.time()

    actual_seed = seed if seed >= 0 else random.randint(0, 2**32 - 1)

    video_bytes = run_inference.remote(
        positive_prompt=prompt,
        width=width, height=height,
        seed=actual_seed, steps=steps,
        cfg_scale=cfg, frames=frames,
        fps=fps, output_format=format,
        use_q6=q6,
    )

    elapsed = time.time() - t0
    path    = _save_locally(video_bytes, format)

    print(f"\n{'='*55}")
    print(f"  ✅ Done in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"  GPU    : {gpu}")
    print(f"  Frames : {frames} @ {fps}fps")
    print(f"  Seed   : {actual_seed}")
    print(f"  Output : {path}")
    print(f"{'='*55}")
