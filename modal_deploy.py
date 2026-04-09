"""
Modal AI Deployment — WAN 2.1 StyleTuner
=========================================
Deploy the Gradio app AND training workers on Modal AI.

Usage:
  modal serve modal_deploy.py          # serve Gradio app
  modal run   modal_deploy.py::train   # launch a training run
"""

import modal
import os
import sys
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Modal App & Resources
# ─────────────────────────────────────────────────────────────────────────────

app = modal.App("wan21-styletuner")

# Persistent volume for model weights, datasets, and checkpoints
volume = modal.Volume.from_name("wan21-data", create_if_missing=True)

# GPU-accelerated image with all deps
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(["ffmpeg", "git", "libgl1", "libglib2.0-0"])
    .pip_install([
        # Core ML
        "torch==2.3.0+cu121",
        "torchvision==0.18.0+cu121",
        "torchaudio==2.3.0+cu121",
        "--index-url", "https://download.pytorch.org/whl/cu121",
    ])
    .pip_install([
        "transformers>=4.40",
        "diffusers>=0.28",
        "peft>=0.10",
        "accelerate>=0.30",
        "bitsandbytes>=0.43",
        "xformers",
        "huggingface_hub[hf_xet]>=0.22",
        "einops",
        "imageio>=2.34",
        "imageio-ffmpeg",
        "decord",
        "av",
        "gradio>=4.40",
        "lion-pytorch",
    ])
    .copy_local_dir("src", "/app/src")
    .copy_local_dir("configs", "/app/configs")
)

# Secrets
hf_secret = modal.Secret.from_name("huggingface-token", required=False)


# ─────────────────────────────────────────────────────────────────────────────
# Gradio App on Modal (A10G)
# ─────────────────────────────────────────────────────────────────────────────

@app.function(
    gpu=modal.gpu.A10G(),
    image=image,
    volumes={"/data": volume},
    secrets=[hf_secret],
    timeout=3600 * 4,
    allow_concurrent_inputs=5,
)
@modal.web_endpoint(method="GET")
def serve_app():
    """Serve the Gradio app on Modal."""
    import subprocess
    import sys
    os.chdir("/app")
    subprocess.Popen([sys.executable, "app.py"])
    import time; time.sleep(5)
    return {"status": "running", "url": "http://localhost:7860"}


# ─────────────────────────────────────────────────────────────────────────────
# Training Worker
# ─────────────────────────────────────────────────────────────────────────────

@app.function(
    gpu=modal.gpu.A10G(count=1),  # swap to A100 for larger runs
    image=image,
    volumes={"/data": volume},
    secrets=[hf_secret],
    timeout=3600 * 10,
    memory=32768,
)
def train(config: dict = None):
    """
    Run style-tuning training on Modal A10G.

    Example:
        modal run modal_deploy.py::train
    """
    import json
    import sys
    sys.path.insert(0, "/app/src")
    from train_wan21 import run_training

    if config is None:
        cfg_path = "/app/configs/training_config.json"
        if not Path(cfg_path).exists():
            raise FileNotFoundError(
                f"No config at {cfg_path}. "
                "Upload your config from the Gradio app first."
            )
        with open(cfg_path) as f:
            config = json.load(f)

    # Override paths for Modal volume
    config["dataset_path"] = config.get("dataset_path", "/data/dataset")
    config["output_dir"]   = config.get("output_dir",   "/data/outputs/styletuner_run")
    config["model_path"]   = config.get("model_path",   "/data/models/wan21_base")

    print("[Modal] Training started with config:")
    print(json.dumps(config, indent=2))

    result = run_training(config)
    volume.commit()  # persist changes
    print(f"[Modal] Training complete. Output: {result}")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Model Download Helper
# ─────────────────────────────────────────────────────────────────────────────

@app.function(
    image=image,
    volumes={"/data": volume},
    secrets=[hf_secret],
    timeout=3600,
)
def download_model(model_id: str = "Wan-AI/Wan2.1-T2V-1.3B", local_dir: str = "/data/models/wan21_base"):
    """Pre-download WAN 2.1 weights into the Modal volume."""
    from huggingface_hub import snapshot_download, login
    token = os.environ.get("HF_TOKEN", "")
    if token:
        login(token=token)
    path = snapshot_download(repo_id=model_id, local_dir=local_dir)
    volume.commit()
    print(f"[Modal] Model downloaded: {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────────────────────────────────────

@app.local_entrypoint()
def main(action: str = "train", config_path: str = "configs/training_config.json"):
    """
    Usage:
        modal run modal_deploy.py                         # default: train
        modal run modal_deploy.py --action download_model
        modal run modal_deploy.py --config_path my_cfg.json
    """
    import json

    if action == "download_model":
        result = download_model.remote()
        print(f"Done: {result}")

    elif action == "train":
        cfg = None
        if Path(config_path).exists():
            with open(config_path) as f:
                cfg = json.load(f)
        result = train.remote(cfg)
        print(f"Training result: {result}")

    else:
        print(f"Unknown action: {action}. Use: train | download_model")
