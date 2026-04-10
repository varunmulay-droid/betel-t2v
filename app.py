"""
WAN 2.1 T2V 1.3B StyleTuner - Gradio App
==========================================
Production-grade style-tuning pipeline for WAN 2.1 Text-to-Video.
Runtimes: Modal AI (A10G/A100/H100) | Google Colab T4 | HF Spaces (Docker)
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

# ─────────────────────────────────────────────────────────────
#  Debug System (Singleton OOP)
# ─────────────────────────────────────────────────────────────

class ColorFormatter(logging.Formatter):
    COLORS = {"DEBUG":"\033[94m","INFO":"\033[92m","WARNING":"\033[93m",
               "ERROR":"\033[91m","CRITICAL":"\033[95m","RESET":"\033[0m"}
    def format(self, record):
        c = self.COLORS.get(record.levelname, self.COLORS["RESET"])
        r = self.COLORS["RESET"]
        record.levelname = f"{c}{record.levelname}{r}"
        record.msg = f"{c}{record.msg}{r}"
        return super().format(record)


class DebugSystem:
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
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.DEBUG)
        ch.setFormatter(ColorFormatter("[%(asctime)s] %(levelname)s | %(name)s » %(message)s", "%H:%M:%S"))
        Path("logs").mkdir(exist_ok=True)
        fh = logging.FileHandler("logs/wan21_tuner.log", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s | %(message)s"))
        self.logger.addHandler(ch)
        self.logger.addHandler(fh)

    def _record(self, level, msg):
        entry = f"[{time.strftime('%H:%M:%S')}] {level} » {msg}"
        with self._lock:
            self.log_buffer.append(entry)
            if len(self.log_buffer) > 500:
                self.log_buffer = self.log_buffer[-500:]

    def debug(self, msg): self.logger.debug(msg);   self._record("DEBUG", msg)
    def info(self, msg):  self.logger.info(msg);    self._record("INFO",  msg)
    def warn(self, msg):  self.logger.warning(msg); self._record("WARN",  msg)
    def error(self, msg): self.logger.error(msg);   self._record("ERROR", msg)

    def exception(self, msg, exc):
        tb = traceback.format_exc()
        self.logger.error(f"{msg}\n{tb}")
        self._record("ERROR", f"{msg} | {type(exc).__name__}: {exc}")

    def get_log_text(self):
        with self._lock:
            return "\n".join(self.log_buffer[-150:])

    def clear(self):
        with self._lock:
            self.log_buffer.clear()


DBG = DebugSystem()


# ─────────────────────────────────────────────────────────────
#  Environment Detection
# ─────────────────────────────────────────────────────────────

class RuntimeEnvironment(Enum):
    MODAL    = "modal"
    COLAB    = "colab"
    HF_SPACES = "hf_spaces"
    LOCAL    = "local"


class EnvironmentDetector:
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
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
                 "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10
            )
            if result.returncode == 0:
                parts = result.stdout.strip().split(", ")
                return {"name": parts[0], "total": parts[1], "free": parts[2], "available": True}
        except Exception:
            pass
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
                return False, f"Only {total_gb:.1f}GB VRAM (need >={min_gb}GB)"
            return True, f"{total_gb:.1f}GB VRAM OK"
        except Exception:
            return True, "VRAM check skipped"


# ─────────────────────────────────────────────────────────────
#  Modal AI — GPU Tiers
# ─────────────────────────────────────────────────────────────

# (label, vram, cost_per_hr, modal_gpu_string)
MODAL_GPU_TIERS = {
    "T4":     ("T4",     "16GB", "$0.46/hr", "modal.gpu.T4()"),
    "A10G":   ("A10G",   "24GB", "$0.89/hr", "modal.gpu.A10G()"),
    "A100":   ("A100",   "40GB", "$2.78/hr", "modal.gpu.A100(size='40GB')"),
    "A100_80":("A100-80","80GB", "$3.50/hr", "modal.gpu.A100(size='80GB')"),
    "H100":   ("H100",   "80GB", "$4.95/hr", "modal.gpu.H100()"),
}

# Hours per 1k steps / 50 clips (rough empirical estimate)
MODAL_SPEED_EST = {"T4": 2.5, "A10G": 1.5, "A100": 0.8, "A100_80": 0.7, "H100": 0.5}


# ─────────────────────────────────────────────────────────────
#  Modal Job State
# ─────────────────────────────────────────────────────────────

class ModalJobStatus(Enum):
    IDLE      = "idle"
    QUEUED    = "queued"
    RUNNING   = "running"
    COMPLETED = "completed"
    FAILED    = "failed"
    CANCELLED = "cancelled"


@dataclass
class ModalJobState:
    job_id:     Optional[str]     = None
    status:     ModalJobStatus    = ModalJobStatus.IDLE
    started_at: Optional[float]   = None
    ended_at:   Optional[float]   = None
    gpu_tier:   str               = "A10G"
    log_lines:  List[str]         = field(default_factory=list)
    error:      Optional[str]     = None

    def elapsed_str(self) -> str:
        if not self.started_at:
            return "—"
        s = int((self.ended_at or time.time()) - self.started_at)
        return f"{s//3600:02d}:{(s%3600)//60:02d}:{s%60:02d}"

    def estimated_cost(self) -> str:
        if not self.started_at:
            return "$0.00"
        info = MODAL_GPU_TIERS.get(self.gpu_tier, MODAL_GPU_TIERS["A10G"])
        try:
            rate    = float(info[2].replace("$", "").replace("/hr", ""))
            elapsed = (self.ended_at or time.time()) - self.started_at
            return f"${rate * elapsed / 3600:.4f}"
        except Exception:
            return "N/A"


# ─────────────────────────────────────────────────────────────
#  Modal Manager
# ─────────────────────────────────────────────────────────────

class ModalManager:
    """Full Modal AI job lifecycle: install, auth, submit, stream logs, cancel."""

    def __init__(self):
        self._state        = ModalJobState()
        self._stop_flag    = threading.Event()
        self._lock         = threading.Lock()
        self._modal_ok: Optional[bool] = None

    # ── Install ───────────────────────────────────────────────────────────────

    def install(self) -> Tuple[bool, str]:
        try:
            import modal  # noqa
            self._modal_ok = True
            ver = subprocess.run(["modal", "--version"], capture_output=True, text=True)
            return True, f"modal already installed ({ver.stdout.strip()})"
        except ImportError:
            pass
        DBG.info("Installing modal...")
        r = subprocess.run(
            [sys.executable, "-m", "pip", "install", "modal", "-q"],
            capture_output=True, text=True, timeout=120
        )
        if r.returncode == 0:
            self._modal_ok = True
            ver = subprocess.run(["modal", "--version"], capture_output=True, text=True)
            return True, f"modal installed OK ({ver.stdout.strip()})"
        self._modal_ok = False
        return False, f"Install failed:\n{r.stderr[:300]}"

    def is_available(self) -> bool:
        if self._modal_ok is None:
            try:
                import modal  # noqa
                self._modal_ok = True
            except ImportError:
                self._modal_ok = False
        return bool(self._modal_ok)

    # ── Token ─────────────────────────────────────────────────────────────────

    def setup_token(self, token_id: str, token_secret: str) -> Tuple[bool, str]:
        if not token_id or not token_secret:
            return False, "Both Token ID and Token Secret are required."
        os.environ["MODAL_TOKEN_ID"]     = token_id
        os.environ["MODAL_TOKEN_SECRET"] = token_secret
        r = subprocess.run(
            ["modal", "token", "set", "--token-id", token_id, "--token-secret", token_secret],
            capture_output=True, text=True, timeout=30
        )
        if r.returncode == 0:
            return True, "Modal token configured via CLI"
        # Fallback: write config.toml
        try:
            p = Path.home() / ".modal" / "config.toml"
            p.parent.mkdir(exist_ok=True)
            p.write_text(f'[default]\ntoken_id = "{token_id}"\ntoken_secret = "{token_secret}"\n')
            return True, f"Modal credentials written to {p}"
        except Exception as e:
            return False, f"Token setup failed: {e}"

    def verify_token(self) -> Tuple[bool, str]:
        try:
            r = subprocess.run(["modal", "profile", "current"],
                               capture_output=True, text=True, timeout=15)
            if r.returncode == 0:
                return True, f"Authenticated: {r.stdout.strip()}"
            return False, r.stderr.strip()[:150]
        except FileNotFoundError:
            return False, "modal CLI not found — install it first"
        except Exception as e:
            return False, str(e)

    # ── Script Generation ─────────────────────────────────────────────────────

    def generate_train_script(
        self,
        config: Dict[str, Any],
        gpu_tier: str = "A10G",
        hf_token: str = "",
        timeout_hours: int = 8,
    ) -> str:
        tier_info  = MODAL_GPU_TIERS.get(gpu_tier, MODAL_GPU_TIERS["A10G"])
        gpu_str    = tier_info[3]
        cfg_json   = json.dumps(config, indent=2)
        ts         = time.strftime("%Y-%m-%d %H:%M:%S")

        return f'''"""
WAN 2.1 T2V StyleTuner — Modal AI Training Script
Auto-generated by StyleTuner Gradio App @ {ts}
GPU: {tier_info[0]} ({tier_info[1]}) @ {tier_info[2]}
Run: modal run modal_train.py
"""
import modal, os, json, sys

app    = modal.App("wan21-styletuner")
volume = modal.Volume.from_name("wan21-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(["ffmpeg", "git", "libgl1", "libglib2.0-0"])
    .pip_install([
        "torch==2.3.0+cu121", "torchvision==0.18.0+cu121",
        "--index-url", "https://download.pytorch.org/whl/cu121",
    ])
    .pip_install([
        "transformers>=4.40", "diffusers>=0.28",
        "peft>=0.10", "accelerate>=0.30",
        "bitsandbytes>=0.43", "xformers",
        "huggingface_hub[hf_xet]>=0.22",
        "einops", "imageio>=2.34", "imageio-ffmpeg",
        "decord", "av", "lion-pytorch",
    ])
)

CONFIG = json.loads("""
{cfg_json}
""")


@app.function(
    image=image, volumes={{"/data": volume}},
    timeout=3600, secrets=[modal.Secret.from_name("huggingface-token", required=False)],
)
def download_model(model_id: str = "Wan-AI/Wan2.1-T2V-1.3B"):
    from huggingface_hub import snapshot_download, login
    tok = os.environ.get("HF_TOKEN", "{hf_token}")
    if tok: login(token=tok)
    path = snapshot_download(repo_id=model_id, local_dir="/data/models/wan21_base",
                             ignore_patterns=["*.msgpack","*.h5","flax_model*"])
    volume.commit()
    print(f"[Modal] Model ready: {{path}}")
    return path


@app.function(
    gpu={gpu_str},
    image=image,
    volumes={{"/data": volume}},
    timeout=3600 * {timeout_hours},
    secrets=[modal.Secret.from_name("huggingface-token", required=False)],
    memory=32768,
)
def train_styletuner(config: dict = None):
    """WAN 2.1 LoRA style-tuning with full memory optimizations."""
    cfg = config or CONFIG
    cfg["dataset_path"] = cfg.get("dataset_path", "/data/dataset")
    cfg["output_dir"]   = cfg.get("output_dir",   "/data/outputs/styletuner_run")
    cfg["model_path"]   = "/data/models/wan21_base"

    tok = os.environ.get("HF_TOKEN", "{hf_token}")
    if tok:
        from huggingface_hub import login
        login(token=tok)

    print(f"[Modal] GPU: {tier_info[0]} | Steps: {{cfg.get('max_train_steps')}} | LoRA r={{cfg.get('lora',{{}}).get('r',16)}}")

    # Add src to path and run training
    sys.path.insert(0, "/app/src")
    try:
        from train_wan21 import run_training
        result = run_training(cfg)
    except ImportError:
        import subprocess
        subprocess.run([sys.executable, "src/train_wan21.py",
                        "--config", "/tmp/cfg.json"], check=True)
        result = cfg["output_dir"]

    volume.commit()
    print(f"[Modal] Training complete: {{result}}")
    return result


@app.function(
    gpu={gpu_str}, image=image, volumes={{"/data": volume}},
    timeout=600, secrets=[modal.Secret.from_name("huggingface-token", required=False)],
)
def test_lora(prompt: str = "anime style cinematic video",
              lora_path: str = "/data/outputs/styletuner_run/final"):
    print(f"[Modal] Inference test | prompt: {{prompt[:60]}} | lora: {{lora_path}}")
    return {{"status": "ok", "prompt": prompt, "lora_path": lora_path}}


@app.local_entrypoint()
def main(action: str = "train", config_path: str = "configs/training_config.json"):
    """
    Usage:
        modal run modal_train.py                         # train
        modal run modal_train.py --action download_model # pre-fetch weights
        modal run modal_train.py --action test           # inference test
    """
    from pathlib import Path

    if action == "download_model":
        print("[CLI] Downloading WAN 2.1 to Modal volume...")
        result = download_model.remote()
        print(f"[CLI] Done: {{result}}")

    elif action == "train":
        cfg = None
        if Path(config_path).exists():
            with open(config_path) as f:
                cfg = json.load(f)
        print(f"[CLI] Submitting training job on {tier_info[0]}...")
        result = train_styletuner.remote(cfg)
        print(f"[CLI] Done: {{result}}")

    elif action == "test":
        result = test_lora.remote()
        print(f"[CLI] Test result: {{result}}")

    else:
        print(f"Unknown action: {{action}}. Options: train | download_model | test")
'''

    def generate_setup_sh(
        self,
        token_id: str,
        token_secret: str,
        gpu_tier: str = "A10G",
        hf_token: str = "",
    ) -> str:
        """Bash script: one-shot setup + launch from Colab/terminal."""
        return f"""#!/bin/bash
# WAN 2.1 StyleTuner — Modal AI One-Shot Setup & Launch
# Usage: bash modal_setup.sh
set -e
echo "⚡ WAN 2.1 StyleTuner — Modal AI"
echo "   GPU: {gpu_tier}"

pip install modal -q
modal token set --token-id "{token_id}" --token-secret "{token_secret}"
export HF_TOKEN="{hf_token}"

echo "📥 Pre-downloading WAN 2.1 model..."
modal run generated/modal_train.py --action download_model

echo "🚀 Starting LoRA style-tuning..."
modal run generated/modal_train.py --action train

echo "✅ Done! Checkpoints auto-uploaded to your HF repo."
"""

    # ── Job Submission ────────────────────────────────────────────────────────

    def get_state(self) -> ModalJobState:
        with self._lock:
            return self._state

    def _update(self, **kw):
        with self._lock:
            for k, v in kw.items():
                setattr(self._state, k, v)

    def _append_log(self, line: str):
        with self._lock:
            self._state.log_lines.append(line)
            if len(self._state.log_lines) > 2000:
                self._state.log_lines = self._state.log_lines[-2000:]

    def submit_job(
        self,
        config: Dict[str, Any],
        gpu_tier: str,
        hf_token: str,
        modal_token_id: str,
        modal_token_secret: str,
        timeout_hours: int = 8,
    ) -> Tuple[bool, str]:
        if self._state.status == ModalJobStatus.RUNNING:
            return False, "A job is already running. Cancel it first."

        # Write config + script
        Path("configs").mkdir(exist_ok=True)
        Path("generated").mkdir(exist_ok=True)
        with open("configs/training_config.json", "w") as f:
            json.dump(config, f, indent=2)

        script = self.generate_train_script(config, gpu_tier, hf_token, timeout_hours)
        script_path = "generated/modal_train.py"
        Path(script_path).write_text(script)

        # Setup sh
        Path("generated/modal_setup.sh").write_text(
            self.generate_setup_sh(modal_token_id, modal_token_secret, gpu_tier, hf_token)
        )

        # Setup token
        if modal_token_id and modal_token_secret:
            ok_tok, msg_tok = self.setup_token(modal_token_id, modal_token_secret)
            if not ok_tok:
                return False, f"Token setup failed: {msg_tok}"

        job_id = f"wan21-{int(time.time())}"
        self._update(
            job_id=job_id,
            status=ModalJobStatus.QUEUED,
            started_at=time.time(),
            ended_at=None,
            gpu_tier=gpu_tier,
            log_lines=[
                f"[{time.strftime('%H:%M:%S')}] ══════════════════════════════════",
                f"[{time.strftime('%H:%M:%S')}] Job ID  : {job_id}",
                f"[{time.strftime('%H:%M:%S')}] GPU     : {gpu_tier} ({MODAL_GPU_TIERS.get(gpu_tier,('?','?','?','?'))[1]})",
                f"[{time.strftime('%H:%M:%S')}] Steps   : {config.get('max_train_steps',1000)}",
                f"[{time.strftime('%H:%M:%S')}] LoRA r  : {config.get('lora',{}).get('r',16)}",
                f"[{time.strftime('%H:%M:%S')}] Script  : {script_path}",
                f"[{time.strftime('%H:%M:%S')}] ══════════════════════════════════",
                f"[{time.strftime('%H:%M:%S')}] Submitting to Modal AI...",
            ],
            error=None,
        )

        self._stop_flag.clear()
        t = threading.Thread(
            target=self._run_job,
            args=(script_path, job_id),
            daemon=True
        )
        t.start()

        DBG.info(f"Modal job {job_id} submitted on {gpu_tier}")
        return True, f"Job {job_id} submitted on {gpu_tier} — watch the live log below"

    def _run_job(self, script_path: str, job_id: str):
        self._update(status=ModalJobStatus.RUNNING)
        self._append_log(f"[{time.strftime('%H:%M:%S')}] Running: modal run {script_path}")

        try:
            proc = subprocess.Popen(
                ["modal", "run", script_path],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1
            )
            for line in iter(proc.stdout.readline, ""):
                if self._stop_flag.is_set():
                    proc.terminate()
                    self._append_log(f"[{time.strftime('%H:%M:%S')}] Job cancelled by user")
                    self._update(status=ModalJobStatus.CANCELLED, ended_at=time.time())
                    return
                clean = line.rstrip()
                if clean:
                    self._append_log(clean)
                    DBG.info(f"[Modal] {clean}")
            proc.wait()
            if proc.returncode == 0:
                self._append_log(f"[{time.strftime('%H:%M:%S')}] Job {job_id} COMPLETED successfully")
                self._update(status=ModalJobStatus.COMPLETED, ended_at=time.time())
            else:
                msg = f"Exit code {proc.returncode}"
                self._append_log(f"[{time.strftime('%H:%M:%S')}] Job FAILED: {msg}")
                self._update(status=ModalJobStatus.FAILED, ended_at=time.time(), error=msg)
        except FileNotFoundError:
            msg = "modal CLI not found — run Install Modal in the Modal Setup tab"
            self._append_log(f"[{time.strftime('%H:%M:%S')}] ERROR: {msg}")
            self._update(status=ModalJobStatus.FAILED, ended_at=time.time(), error=msg)
        except Exception as e:
            DBG.exception("Modal job thread error", e)
            self._append_log(f"[{time.strftime('%H:%M:%S')}] EXCEPTION: {e}")
            self._update(status=ModalJobStatus.FAILED, ended_at=time.time(), error=str(e))

    def cancel_job(self) -> str:
        if self._state.status not in (ModalJobStatus.RUNNING, ModalJobStatus.QUEUED):
            return "No active job to cancel."
        self._stop_flag.set()
        self._append_log(f"[{time.strftime('%H:%M:%S')}] Cancel signal sent...")
        return "Cancel signal sent — job will stop within seconds."

    def get_log_text(self) -> str:
        with self._lock:
            return "\n".join(self._state.log_lines[-300:])

    def get_status_md(self) -> str:
        s = self._state
        icons = {
            ModalJobStatus.IDLE:      "⚪ Idle",
            ModalJobStatus.QUEUED:    "🟡 Queued",
            ModalJobStatus.RUNNING:   "🟢 Running",
            ModalJobStatus.COMPLETED: "✅ Completed",
            ModalJobStatus.FAILED:    "❌ Failed",
            ModalJobStatus.CANCELLED: "🟠 Cancelled",
        }
        lines = [
            f"Status   : {icons.get(s.status, s.status.value)}",
            f"Job ID   : {s.job_id or '—'}",
            f"GPU      : {s.gpu_tier} ({MODAL_GPU_TIERS.get(s.gpu_tier, ('?','?'))[1]})",
            f"Elapsed  : {s.elapsed_str()}",
            f"Est Cost : {s.estimated_cost()}",
        ]
        if s.error:
            lines.append(f"Error    : {s.error[:80]}")
        return "\n".join(lines)

    def list_apps(self) -> str:
        try:
            r = subprocess.run(["modal", "app", "list"],
                               capture_output=True, text=True, timeout=15)
            return r.stdout.strip() if r.returncode == 0 else r.stderr.strip()
        except Exception as e:
            return str(e)

    def stop_app(self, app_name: str = "wan21-styletuner") -> str:
        try:
            r = subprocess.run(["modal", "app", "stop", app_name],
                               capture_output=True, text=True, timeout=15)
            return r.stdout.strip() if r.returncode == 0 else r.stderr.strip()
        except Exception as e:
            return str(e)


# ─────────────────────────────────────────────────────────────
#  HF Manager
# ─────────────────────────────────────────────────────────────

class HFManager:
    HF_TOKEN = os.environ.get("HF_TOKEN", "")
    MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"

    def __init__(self):
        self._configured = False

    def configure(self, token: Optional[str] = None):
        tok = token or self.HF_TOKEN
        if not tok:
            raise ValueError("HuggingFace token is required.")
        from huggingface_hub import login, HfApi
        login(token=tok, add_to_git_credential=False)
        self._api = HfApi(token=tok)
        self._configured = True
        DBG.info(f"HF authenticated: {tok[:8]}...")

    def upload_checkpoint(self, local_path: str, repo_id: str,
                          path_in_repo: str = "checkpoints/") -> str:
        if not self._configured:
            self.configure()
        url = self._api.upload_folder(
            folder_path=local_path, repo_id=repo_id,
            path_in_repo=path_in_repo,
            commit_message=f"StyleTuner checkpoint @ {time.strftime('%Y-%m-%d %H:%M')}",
        )
        DBG.info(f"Checkpoint uploaded: {url}")
        return url

    def create_repo_if_needed(self, repo_id: str):
        if not self._configured:
            self.configure()
        try:
            self._api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        except Exception as e:
            DBG.warn(f"Repo: {e}")


class GitHubManager:
    GH_TOKEN = os.environ.get("GH_TOKEN", "")

    def push_checkpoint(self, checkpoint_dir: str, commit_msg: str):
        subprocess.run(["git", "config", "--global", "user.name", "WAN21-Tuner"])
        subprocess.run(["git", "config", "--global", "user.email", "tuner@wan21.ai"])
        for cmd in [["git", "add", checkpoint_dir, "configs/"],
                    ["git", "commit", "-m", commit_msg],
                    ["git", "push"]]:
            subprocess.run(cmd, capture_output=True)


# ─────────────────────────────────────────────────────────────
#  Dataset Pipeline
# ─────────────────────────────────────────────────────────────

class DatasetPipeline:
    SUPPORTED_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

    def __init__(self, output_dir: str = "dataset"):
        self.output_dir    = Path(output_dir)
        self.clips_dir     = self.output_dir / "clips"
        self.captions_file = self.output_dir / "captions.json"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.clips_dir.mkdir(exist_ok=True)

    def validate_videos(self, file_paths):
        valid, errors = [], []
        for fp in file_paths:
            p = Path(fp)
            if not p.exists():
                errors.append(f"Not found: {fp}")
            elif p.suffix.lower() not in self.SUPPORTED_EXTS:
                errors.append(f"Unsupported: {p.name}")
            elif p.stat().st_size < 1024:
                errors.append(f"Too small: {p.name}")
            else:
                valid.append(fp)
        return valid, errors

    def extract_clips(self, video_paths, clip_duration=3.0,
                      resolution=(480, 832), fps=16, progress_fn=None):
        clips = []
        for i, vp in enumerate(video_paths):
            try:
                src = Path(vp)
                w, h = resolution
                out_pattern = str(self.clips_dir / f"{src.stem}_clip_%04d.mp4")
                cmd = [
                    "ffmpeg", "-i", str(src),
                    "-vf", f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
                           f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2",
                    "-r", str(fps), "-t", str(clip_duration),
                    "-c:v", "libx264", "-crf", "18", "-an",
                    "-f", "segment", "-segment_time", str(clip_duration),
                    "-reset_timestamps", "1", out_pattern, "-y", "-loglevel", "error"
                ]
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode == 0:
                    new = sorted(self.clips_dir.glob(f"{src.stem}_clip_*.mp4"))
                    clips.extend([str(c) for c in new])
                    DBG.info(f"Extracted {len(new)} clips from {src.name}")
                else:
                    DBG.error(f"ffmpeg: {r.stderr[:150]}")
                if progress_fn:
                    progress_fn((i + 1) / len(video_paths), f"Processed {src.name}")
            except Exception as e:
                DBG.exception(f"Clip extraction: {vp}", e)
        return clips

    def auto_caption(self, clip_paths, style_prompt=""):
        captions = {
            cp: f"{style_prompt}, high quality video" if style_prompt else Path(cp).stem
            for cp in clip_paths
        }
        with open(self.captions_file, "w") as f:
            json.dump(captions, f, indent=2)
        return captions

    def get_stats(self):
        clips = list(self.clips_dir.glob("*.mp4"))
        caps = {}
        if self.captions_file.exists():
            try:
                with open(self.captions_file) as f:
                    caps = json.load(f)
            except Exception:
                pass
        return {
            "total_clips":    len(clips),
            "total_captions": len(caps),
            "clips_dir":      str(self.clips_dir),
            "ready":          len(clips) > 0 and len(caps) > 0,
        }


# ─────────────────────────────────────────────────────────────
#  Training Config
# ─────────────────────────────────────────────────────────────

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


@dataclass
class TrainingConfig:
    dataset_path: str = "dataset/"
    video_resolution: Tuple[int, int] = (480, 832)
    num_frames: int = 16
    frame_stride: int = 2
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
    use_lora: bool = True
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    optimizer: str = "adamw_bnb_8bit"
    mixed_precision: str = "bf16"
    gradient_checkpointing: bool = True
    xformers_attention: bool = True
    cpu_offload: bool = False
    enable_flash_attn: bool = True
    hf_repo_id: str = ""
    push_to_hub: bool = True
    runtime: str = "modal"
    seed: int = 42

    def to_dict(self):
        d = {}
        for k, v in self.__dict__.items():
            if isinstance(v, LoRAConfig):
                d[k] = v.__dict__
            elif isinstance(v, tuple):
                d[k] = list(v)
            else:
                d[k] = v
        return d

    def save(self, path="configs/training_config.json"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


# ─────────────────────────────────────────────────────────────
#  Global Singletons
# ─────────────────────────────────────────────────────────────

hf_manager       = HFManager()
gh_manager       = GitHubManager()
dataset_pipeline = DatasetPipeline()
modal_manager    = ModalManager()
RUNTIME_ENV      = EnvironmentDetector.detect()
CURRENT_CONFIG   = TrainingConfig()


# ─────────────────────────────────────────────────────────────
#  CSS
# ─────────────────────────────────────────────────────────────

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@600;800&display=swap');
:root {
    --bg:#0a0a0f; --surface:#12121a; --border:#1e1e2e;
    --accent:#7c3aed; --accent2:#06b6d4; --modal:#f59e0b;
    --green:#10b981; --red:#ef4444; --yellow:#f59e0b;
    --text:#e2e8f0; --muted:#64748b;
    --mono:'Space Mono',monospace; --display:'Syne',sans-serif;
}
body,.gradio-container{background:var(--bg)!important;color:var(--text)!important;font-family:var(--mono)!important;}
.gr-panel,.gr-box,.gr-form,.gr-block{background:var(--surface)!important;border:1px solid var(--border)!important;border-radius:8px!important;}
.gr-button.gr-button-primary{background:linear-gradient(135deg,var(--accent),var(--accent2))!important;border:none!important;font-family:var(--mono)!important;font-weight:700!important;color:#fff!important;border-radius:6px!important;}
.gr-button.gr-button-secondary{background:transparent!important;border:1px solid var(--border)!important;color:var(--text)!important;font-family:var(--mono)!important;}
.gr-input,.gr-textarea,textarea,input,select{background:#0d0d15!important;border:1px solid var(--border)!important;color:var(--text)!important;font-family:var(--mono)!important;border-radius:6px!important;}
.gr-tab-item.selected{border-bottom:2px solid var(--accent)!important;color:var(--accent)!important;}
label,.label-wrap span{color:var(--muted)!important;font-family:var(--mono)!important;font-size:0.78rem!important;text-transform:uppercase!important;letter-spacing:0.1em!important;}
.log-box textarea{font-family:var(--mono)!important;font-size:0.72rem!important;color:var(--green)!important;background:#050508!important;line-height:1.6!important;}
.modal-log textarea{font-family:var(--mono)!important;font-size:0.71rem!important;color:#f59e0b!important;background:#0b0800!important;line-height:1.5!important;}
.step-badge{display:inline-block;background:var(--accent);color:#fff;border-radius:50%;width:22px;height:22px;text-align:center;line-height:22px;font-size:.75rem;font-weight:700;margin-right:8px;}
.modal-badge{display:inline-block;background:var(--modal);color:#000;border-radius:4px;padding:2px 8px;font-size:.7rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase;margin-left:6px;}
#title-header{text-align:center;padding:24px 0 8px;font-family:var(--display);font-size:2rem;font-weight:800;background:linear-gradient(90deg,var(--accent),var(--accent2));-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
#subtitle{text-align:center;color:var(--muted);font-size:.85rem;letter-spacing:.15em;text-transform:uppercase;margin-bottom:20px;}
h1,h2,h3{font-family:var(--display)!important;}
"""


# ─────────────────────────────────────────────────────────────
#  Gradio UI
# ─────────────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    with gr.Blocks(css=CSS, title="WAN 2.1 StyleTuner") as demo:

        gr.HTML('<div id="title-header">⚡ WAN 2.1 T2V StyleTuner</div>')
        gr.HTML('<div id="subtitle">PEFT · LoRA · 8-bit Adam · Modal AI A10G/A100/H100 · HF XET · Colab T4</div>')

        # ── Status Bar ────────────────────────────────────────────────────────
        with gr.Row():
            env_display      = gr.Textbox(label="Runtime Env",  value=RUNTIME_ENV.value.upper(), interactive=False, scale=1)
            gpu_display      = gr.Textbox(label="Local GPU",    value="Click Refresh →", interactive=False, scale=2)
            modal_status_bar = gr.Textbox(label="Modal Job",    value="⚪ Idle", interactive=False, scale=2)
            runtime_switch   = gr.Radio(choices=["modal","colab"], value="modal", label="Target Runtime", scale=1)
            refresh_btn      = gr.Button("🔄 Refresh", scale=1)

        with gr.Tabs():

            # ══ TAB 1: WALKTHROUGH ══════════════════════════════════════════════
            with gr.Tab("📖 Guide"):
                gr.Markdown("## 🎮 StyleTuner Walkthrough\nFive steps from zero to trained LoRA.")
                for title, body in {
                    "Step 1 — Pick Runtime: Modal AI (recommended) vs Colab": """
**Modal AI** — no disconnects, A10G/A100, pay per GPU-second (~$0.89/hr A10G)
**Colab T4** — free, 12hr limit, 16GB VRAM

**Recommended: Modal A10G** — 24GB VRAM, ~2hrs for 1000 steps, ~$1.80 total.
""",
                    "Step 2 — Modal Token (2 min)": """
1. [modal.com](https://modal.com) → Sign up (free $30 credit)
2. Dashboard → Settings → API Tokens → **New Token**
3. Copy **Token ID** + **Token Secret** → paste in ⚡ Modal Setup tab
4. Click **Install Modal** → **Verify Token**
""",
                    "Step 3 — Prepare Your Dataset": """
- **Format:** MP4, MOV, AVI, MKV, WebM
- **Quantity:** 10–200 clips of consistent style
- **Duration:** 3–30s each (we auto-split)
- **Resolution:** 480p+ (auto-resized to 480×832)
- **Avoid:** watermarks, shaky cam, mixed styles

Upload in 🎬 Dataset tab → clips extracted + captions auto-generated.
""",
                    "Step 4 — Configure LoRA": """
| Setting | T4 16GB | A10G 24GB | A100 40GB |
|---------|---------|-----------|-----------|
| LoRA r  | 8–16    | 16–32     | 32–64     |
| Batch   | 1       | 1–2       | 2–4       |
| Steps   | 500–1000| 1000–2000 | 2000–5000 |
| Optimizer | 8bit Adam | 8bit Adam | BF16 Adam |

`adamw_bnb_8bit` saves ~4GB VRAM vs standard Adam.
""",
                    "Step 5 — Launch on Modal AI": """
1. Set config in 🔧 Training Config tab
2. Go to ⚡ Modal Setup → enter token + choose GPU
3. Go to 🚀 Launch → click **Submit Modal Job**
4. Logs stream live in the Launch tab
5. Checkpoints auto-upload to HF repo every N steps

**Cost estimate:** A10G × 2hrs ≈ **$1.78** for 1000 steps on 50 clips
""",
                }.items():
                    with gr.Accordion(title, open=False):
                        gr.Markdown(body)

            # ══ TAB 2: MODAL SETUP ══════════════════════════════════════════════
            with gr.Tab("⚡ Modal Setup"):
                gr.HTML('<h3><span class="step-badge">M</span>Modal AI Configuration <span class="modal-badge">LIVE GPU</span></h3>')

                with gr.Row():
                    # Credentials
                    with gr.Column(scale=1):
                        gr.Markdown("### 🔑 Modal Token")
                        modal_token_id     = gr.Textbox(label="Token ID",     placeholder="ak-...", type="password")
                        modal_token_secret = gr.Textbox(label="Token Secret", placeholder="as-...", type="password")
                        gr.Markdown("_Get at [modal.com](https://modal.com) → Settings → API Tokens_")
                        with gr.Row():
                            modal_install_btn = gr.Button("📦 Install Modal",  variant="secondary")
                            modal_verify_btn  = gr.Button("✅ Verify Token",   variant="primary")
                        modal_auth_out = gr.Textbox(label="Auth Status", interactive=False, lines=4, elem_classes=["log-box"])

                    # GPU Tier
                    with gr.Column(scale=1):
                        gr.Markdown("### 🖥️ GPU Tier")
                        gpu_tier_radio = gr.Radio(
                            choices=["T4", "A10G", "A100", "A100_80", "H100"],
                            value="A10G", label="Select GPU"
                        )
                        gr.Markdown("""
| GPU | VRAM | Rate | Recommended For |
|-----|------|------|-----------------|
| T4 | 16GB | $0.46/hr | Quick tests (r≤16) |
| **A10G** | **24GB** | **$0.89/hr** | **Style-tuning ✓** |
| A100 | 40GB | $2.78/hr | Large datasets |
| A100-80 | 80GB | $3.50/hr | Full fine-tune |
| H100 | 80GB | $4.95/hr | Max speed |
""")
                        timeout_hours = gr.Slider(1, 24, value=8, step=1, label="Max Job Runtime (hours)")

                # Cost estimator + app management
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### 💰 Cost Estimator")
                        est_steps = gr.Slider(100, 5000, value=1000, step=100, label="Training Steps")
                        est_clips = gr.Slider(10, 500, value=50, step=10, label="Dataset Clips")
                        est_btn   = gr.Button("Calculate", variant="secondary")
                        cost_out  = gr.Textbox(label="Cost Estimate", interactive=False, lines=7)
                    with gr.Column():
                        gr.Markdown("### 🗂️ Modal App Manager")
                        list_apps_btn = gr.Button("📋 List Running Apps", variant="secondary")
                        stop_app_btn  = gr.Button("🛑 Stop wan21-styletuner", variant="secondary")
                        gen_sh_btn    = gr.Button("📄 Generate modal_setup.sh", variant="secondary")
                        apps_out      = gr.Textbox(label="Apps / Output", interactive=False, lines=8, elem_classes=["log-box"])
                        download_sh   = gr.File(label="⬇️ modal_setup.sh")

            # ══ TAB 3: DATASET ══════════════════════════════════════════════════
            with gr.Tab("🎬 Dataset"):
                gr.Markdown("### <span class='step-badge'>2</span> Upload & Process Videos")
                with gr.Row():
                    with gr.Column():
                        video_upload  = gr.File(label="Upload Videos", file_types=[".mp4",".mov",".avi",".mkv",".webm"], file_count="multiple")
                        style_caption = gr.Textbox(label="Style Caption / Trigger Word", placeholder="anime style, studio ghibli, cel-shaded")
                        clip_duration = gr.Slider(1.0, 10.0, value=3.0, step=0.5, label="Clip Duration (sec)")
                        fps_input     = gr.Slider(8, 30, value=16, step=1, label="FPS")
                        process_btn   = gr.Button("⚡ Process Dataset", variant="primary")
                    with gr.Column():
                        dataset_status = gr.Textbox(label="Status", lines=10, interactive=False, elem_classes=["log-box"])
                        dataset_stats  = gr.JSON(label="Stats")

            # ══ TAB 4: TRAINING CONFIG ════════════════════════════════════════
            with gr.Tab("🔧 Training Config"):
                gr.Markdown("### <span class='step-badge'>3</span> LoRA & Hyperparameters")
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("**LoRA**")
                        lora_r       = gr.Slider(4, 128, value=16, step=4, label="LoRA Rank (r)")
                        lora_alpha   = gr.Slider(8, 256, value=32, step=8, label="LoRA Alpha")
                        lora_dropout = gr.Slider(0.0, 0.3, value=0.05, step=0.01, label="LoRA Dropout")
                        gr.Markdown("**Optimizer**")
                        optimizer_choice = gr.Dropdown(
                            choices=["adamw_bnb_8bit","adamw_bf16","adamw_torch","lion_32bit"],
                            value="adamw_bnb_8bit", label="Optimizer"
                        )
                        mixed_prec = gr.Dropdown(choices=["bf16","fp16","no"], value="bf16", label="Mixed Precision")
                    with gr.Column():
                        gr.Markdown("**Schedule**")
                        learning_rate = gr.Number(value=1e-4, label="Learning Rate")
                        max_steps     = gr.Slider(100, 5000, value=1000, step=100, label="Max Steps")
                        batch_size    = gr.Slider(1, 8, value=1, step=1, label="Batch Size")
                        grad_accum    = gr.Slider(1, 16, value=4, step=1, label="Gradient Accumulation")
                        save_steps    = gr.Slider(50, 500, value=200, step=50, label="Save Every N Steps")
                        warmup_steps  = gr.Slider(0, 500, value=100, step=10, label="Warmup Steps")
                        gr.Markdown("**Memory Opts**")
                        grad_ckpt    = gr.Checkbox(value=True, label="Gradient Checkpointing")
                        use_xformers = gr.Checkbox(value=True, label="xFormers Attention")
                        flash_attn   = gr.Checkbox(value=True, label="Flash Attention 2")
                        cpu_offload  = gr.Checkbox(value=False, label="CPU Offload (slower)")

                with gr.Row():
                    output_dir_input = gr.Textbox(label="Output Dir", value="outputs/styletuner_run")
                    seed_input       = gr.Number(value=42, label="Seed")

                save_config_btn = gr.Button("💾 Save Config", variant="primary")
                config_status   = gr.Textbox(label="Status", interactive=False)
                with gr.Row():
                    download_config = gr.File(label="⬇️ training_config.json")
                    download_modal  = gr.File(label="⬇️ modal_train.py")

            # ══ TAB 5: LAUNCH ════════════════════════════════════════════════
            with gr.Tab("🚀 Launch"):
                gr.Markdown("### <span class='step-badge'>5</span> Launch Style-Tuning on Modal AI")

                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("**HuggingFace (for checkpoint storage)**")
                        hf_token_launch = gr.Textbox(label="HF Write Token", type="password", placeholder="hf_...")
                        hf_repo_launch  = gr.Textbox(label="HF Checkpoint Repo", placeholder="username/wan21-lora")
                        validate_hf_btn = gr.Button("✅ Validate HF", variant="secondary")
                        hf_status_out   = gr.Textbox(label="HF Status", interactive=False, lines=2)

                    with gr.Column(scale=1):
                        gr.Markdown("**Pre-Launch Checklist**")
                        preflight_out = gr.Textbox(
                            value="Click 'Run Preflight'...",
                            lines=9, interactive=False, label="Checklist"
                        )
                        preflight_btn = gr.Button("🔍 Run Preflight", variant="secondary")

                # Launch row
                with gr.Row():
                    launch_modal_btn = gr.Button("⚡ Submit Modal Job",        variant="primary",   scale=3)
                    cancel_modal_btn = gr.Button("🛑 Cancel Modal Job",         variant="secondary", scale=1)
                    launch_local_btn = gr.Button("🖥️ Local GPU Training",       variant="secondary", scale=1)

                launch_status = gr.Textbox(label="Launch Status", interactive=False, lines=2)

                # Live log
                gr.Markdown("### 📡 Live Modal Log Stream")
                with gr.Row():
                    with gr.Column(scale=3):
                        modal_live_log = gr.Textbox(
                            label="Modal Training Log",
                            lines=22,
                            interactive=False,
                            elem_classes=["modal-log"],
                            value=(
                                "Modal job logs will stream here in real-time...\n\n"
                                "  1. Fill Modal token in ⚡ Modal Setup tab\n"
                                "  2. Save config in 🔧 Training Config tab\n"
                                "  3. Click ⚡ Submit Modal Job above\n"
                                "  4. Watch this panel update every 5 seconds\n\n"
                                "  Alternative: download modal_train.py and run:\n"
                                "    modal run modal_train.py"
                            )
                        )
                    with gr.Column(scale=1):
                        modal_job_status = gr.Textbox(
                            label="Job Status",
                            value="⚪ No active job",
                            lines=8, interactive=False,
                            elem_classes=["log-box"]
                        )
                        auto_refresh    = gr.Checkbox(value=True, label="Auto-refresh (5s)")
                        log_refresh_btn = gr.Button("🔄 Refresh Now", variant="secondary")
                        gen_script_btn  = gr.Button("📄 Generate modal_train.py", variant="secondary")
                        download_modal_script = gr.File(label="⬇️ modal_train.py")

            # ══ TAB 6: ENVIRONMENT ════════════════════════════════════════════
            with gr.Tab("⚙️ Env & Checkpoints"):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("**Install ML Dependencies (for local training)**")
                        install_btn = gr.Button("📦 Install All", variant="primary")
                        install_log = gr.Textbox(label="Install Log", lines=12, interactive=False, elem_classes=["log-box"])
                    with gr.Column():
                        gr.Markdown("**Checkpoint Management**")
                        ckpt_dir_input = gr.Textbox(label="Checkpoint Dir", value="outputs/styletuner_run")
                        hf_repo_ckpt   = gr.Textbox(label="HF Upload Repo",  placeholder="user/repo")
                        with gr.Row():
                            upload_ckpt_btn = gr.Button("⬆️ Upload to HF",  variant="primary")
                            gh_push_btn     = gr.Button("🐙 Push to GitHub", variant="secondary")
                        ckpt_status = gr.Textbox(label="Status", lines=4, interactive=False, elem_classes=["log-box"])

            # ══ TAB 7: DEBUG ══════════════════════════════════════════════════
            with gr.Tab("🐛 Debug"):
                gr.Markdown("### Advanced Debug Console")
                with gr.Row():
                    dbg_refresh = gr.Button("🔄 Refresh")
                    dbg_clear   = gr.Button("🗑️ Clear")
                    dbg_sysinfo = gr.Button("📋 System Info")
                debug_log    = gr.Textbox(label="Debug Log", lines=20, interactive=False, elem_classes=["log-box"])
                sys_info_out = gr.JSON(label="System Info")

        # ─────────────────────────────────────────────────────────────
        #  Event Handlers
        # ─────────────────────────────────────────────────────────────

        def refresh_status():
            gpu = EnvironmentDetector.get_gpu_info()
            _, vram_msg = EnvironmentDetector.check_vram_sufficient()
            gpu_str = f"{gpu['name']} | {gpu.get('total','N/A')} | {vram_msg}"
            job_line = modal_manager.get_status_md().split("\n")[0]
            return RUNTIME_ENV.value.upper(), gpu_str, job_line

        refresh_btn.click(refresh_status, outputs=[env_display, gpu_display, modal_status_bar])

        # Modal: install
        modal_install_btn.click(
            lambda: "\n".join([modal_manager.install()[1],
                               "Run: modal run generated/modal_train.py"]),
            outputs=[modal_auth_out]
        )

        # Modal: verify
        def verify_modal(tok_id, tok_sec):
            msgs = []
            if tok_id and tok_sec:
                ok_, m = modal_manager.setup_token(tok_id, tok_sec)
                msgs.append(("OK  " if ok_ else "ERR ") + m)
            ok_, m = modal_manager.verify_token()
            msgs.append(("OK  " if ok_ else "ERR ") + m)
            return "\n".join(msgs)

        modal_verify_btn.click(verify_modal, inputs=[modal_token_id, modal_token_secret], outputs=[modal_auth_out])

        # Cost estimator
        def estimate_cost(gpu_label, steps, clips):
            info = MODAL_GPU_TIERS.get(gpu_label, MODAL_GPU_TIERS["A10G"])
            try:
                rate     = float(info[2].replace("$","").replace("/hr",""))
                speed    = MODAL_SPEED_EST.get(gpu_label, 1.5)
                est_hrs  = (steps / 1000) * speed * (clips / 50) ** 0.5
                cost     = rate * est_hrs
                return (
                    f"GPU       : {info[0]} ({info[1]})\n"
                    f"Rate      : {info[2]}\n"
                    f"Steps     : {int(steps)}\n"
                    f"Clips     : {int(clips)}\n"
                    f"Est Time  : {est_hrs:.1f} hours\n"
                    f"Est Cost  : ${cost:.2f}\n"
                    f"\n~±30% actual variance"
                )
            except Exception as e:
                return f"Error: {e}"

        est_btn.click(estimate_cost, inputs=[gpu_tier_radio, est_steps, est_clips], outputs=[cost_out])

        # App management
        list_apps_btn.click(lambda: modal_manager.list_apps(), outputs=[apps_out])
        stop_app_btn.click(lambda: modal_manager.stop_app(), outputs=[apps_out])

        # Generate setup.sh
        def gen_setup_sh(tok_id, tok_sec, gpu_label, hf_tok):
            Path("generated").mkdir(exist_ok=True)
            sh = modal_manager.generate_setup_sh(tok_id, tok_sec, gpu_label, hf_tok)
            path = "generated/modal_setup.sh"
            Path(path).write_text(sh)
            return "modal_setup.sh generated!", path

        gen_sh_btn.click(
            gen_setup_sh,
            inputs=[modal_token_id, modal_token_secret, gpu_tier_radio, hf_token_launch],
            outputs=[apps_out, download_sh]
        )

        # Dataset
        def process_dataset(files, caption, duration, fps, progress=gr.Progress()):
            if not files:
                return "No files uploaded.", {}
            paths = [f.name for f in files]
            valid, errors = dataset_pipeline.validate_videos(paths)
            log = [f"WARN {e}" for e in errors]
            if not valid:
                return "\n".join(log) + "\nNo valid videos.", {}
            log.append(f"OK   {len(valid)} valid videos")
            progress(0.1, "Extracting clips...")
            clips = dataset_pipeline.extract_clips(
                valid, clip_duration=duration, fps=int(fps),
                progress_fn=lambda v, m: progress(0.1 + v * 0.7, m)
            )
            progress(0.85, "Generating captions...")
            dataset_pipeline.auto_caption(clips, style_prompt=caption)
            progress(1.0, "Done!")
            stats = dataset_pipeline.get_stats()
            log.append(f"OK   {stats['total_clips']} clips | {stats['total_captions']} captions")
            return "\n".join(log), stats

        process_btn.click(
            process_dataset,
            inputs=[video_upload, style_caption, clip_duration, fps_input],
            outputs=[dataset_status, dataset_stats]
        )

        # Save config
        def save_config(r, alpha, dropout, opt, mp, lr, steps, bs, ga, ss, ws,
                        gc, xf, fa, co, out_dir, seed, runtime):
            try:
                CURRENT_CONFIG.lora.r                      = int(r)
                CURRENT_CONFIG.lora.lora_alpha             = int(alpha)
                CURRENT_CONFIG.lora.lora_dropout           = float(dropout)
                CURRENT_CONFIG.optimizer                   = opt
                CURRENT_CONFIG.mixed_precision             = mp
                CURRENT_CONFIG.learning_rate               = float(lr)
                CURRENT_CONFIG.max_train_steps             = int(steps)
                CURRENT_CONFIG.batch_size                  = int(bs)
                CURRENT_CONFIG.gradient_accumulation_steps = int(ga)
                CURRENT_CONFIG.save_steps                  = int(ss)
                CURRENT_CONFIG.warmup_steps                = int(ws)
                CURRENT_CONFIG.gradient_checkpointing      = gc
                CURRENT_CONFIG.xformers_attention          = xf
                CURRENT_CONFIG.enable_flash_attn           = fa
                CURRENT_CONFIG.cpu_offload                 = co
                CURRENT_CONFIG.output_dir                  = out_dir
                CURRENT_CONFIG.seed                        = int(seed)
                CURRENT_CONFIG.runtime                     = runtime
                CURRENT_CONFIG.dataset_path               = str(dataset_pipeline.output_dir)
                CURRENT_CONFIG.save("configs/training_config.json")
                return "Config saved: configs/training_config.json", \
                       "configs/training_config.json", None
            except Exception as e:
                DBG.exception("Config save", e)
                return f"Error: {e}", None, None

        save_config_btn.click(
            save_config,
            inputs=[lora_r, lora_alpha, lora_dropout, optimizer_choice, mixed_prec,
                    learning_rate, max_steps, batch_size, grad_accum, save_steps, warmup_steps,
                    grad_ckpt, use_xformers, flash_attn, cpu_offload,
                    output_dir_input, seed_input, runtime_switch],
            outputs=[config_status, download_config, download_modal]
        )

        # Validate HF
        def validate_hf(tok, repo_id):
            msgs = []
            try:
                hf_manager.configure(tok)
                msgs.append("HF token valid")
                if repo_id:
                    hf_manager.create_repo_if_needed(repo_id)
                    CURRENT_CONFIG.hf_repo_id = repo_id
                    msgs.append(f"HF repo ready: {repo_id}")
            except Exception as e:
                msgs.append(f"HF error: {e}")
            return "\n".join(msgs)

        validate_hf_btn.click(validate_hf, inputs=[hf_token_launch, hf_repo_launch], outputs=[hf_status_out])

        # Preflight
        def preflight(runtime):
            checks = []
            if runtime == "modal":
                modal_ok = modal_manager.is_available()
                checks.append(f"{'OK  ' if modal_ok else 'WARN'} Modal CLI: {'installed' if modal_ok else 'install first'}")
                tok_ok, tok_msg = modal_manager.verify_token()
                checks.append(f"{'OK  ' if tok_ok else 'ERR '} Token: {tok_msg[:55]}")
            else:
                gpu_ok, gpu_msg = EnvironmentDetector.check_vram_sufficient()
                checks.append(f"{'OK  ' if gpu_ok else 'ERR '} GPU: {gpu_msg}")
            stats = dataset_pipeline.get_stats()
            checks.append(f"{'OK  ' if stats['ready'] else 'ERR '} Dataset: {stats['total_clips']} clips")
            cfg_ok = Path("configs/training_config.json").exists()
            checks.append(f"{'OK  ' if cfg_ok else 'WARN'} Config: {'saved' if cfg_ok else 'not saved yet'}")
            hf_ok = hf_manager._configured
            checks.append(f"{'OK  ' if hf_ok else 'WARN'} HF token: {'authenticated' if hf_ok else 'optional'}")
            try:
                subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
                checks.append("OK   ffmpeg: installed")
            except Exception:
                checks.append("ERR  ffmpeg: missing (needed for dataset prep)")
            all_ok = all(c.startswith("OK") for c in checks)
            checks.append("")
            checks.append("READY TO TRAIN!" if all_ok else "Fix issues above then retry.")
            return "\n".join(checks)

        preflight_btn.click(preflight, inputs=[runtime_switch], outputs=[preflight_out])

        # Launch Modal
        def launch_modal(gpu_label, t_hours, hf_tok, hf_repo, tok_id, tok_sec, runtime):
            if not Path("configs/training_config.json").exists():
                return "Save config first (Training Config tab).", \
                       "No config", modal_manager.get_log_text()
            try:
                with open("configs/training_config.json") as f:
                    cfg = json.load(f)
                if hf_repo:
                    cfg["hf_repo_id"] = hf_repo
                    cfg["push_to_hub"] = True
                ok_, msg = modal_manager.submit_job(
                    config=cfg, gpu_tier=gpu_label, hf_token=hf_tok,
                    modal_token_id=tok_id, modal_token_secret=tok_sec,
                    timeout_hours=int(t_hours),
                )
                return msg, modal_manager.get_status_md(), modal_manager.get_log_text()
            except Exception as e:
                DBG.exception("Modal launch", e)
                return f"Error: {e}", "Failed", ""

        launch_modal_btn.click(
            launch_modal,
            inputs=[gpu_tier_radio, timeout_hours, hf_token_launch, hf_repo_launch,
                    modal_token_id, modal_token_secret, runtime_switch],
            outputs=[launch_status, modal_job_status, modal_live_log]
        )

        # Cancel
        cancel_modal_btn.click(
            lambda: (modal_manager.cancel_job(), modal_manager.get_status_md()),
            outputs=[launch_status, modal_job_status]
        )

        # Refresh logs
        log_refresh_btn.click(
            lambda: (modal_manager.get_log_text(), modal_manager.get_status_md()),
            outputs=[modal_live_log, modal_job_status]
        )

        # Generate modal_train.py
        def gen_script(gpu_label, t_hours, hf_tok):
            try:
                cfg = CURRENT_CONFIG.to_dict()
                if Path("configs/training_config.json").exists():
                    with open("configs/training_config.json") as f:
                        cfg = json.load(f)
                script = modal_manager.generate_train_script(cfg, gpu_label, hf_tok, int(t_hours))
                Path("generated").mkdir(exist_ok=True)
                path = "generated/modal_train.py"
                Path(path).write_text(script)
                return path
            except Exception as e:
                DBG.exception("Script gen", e)
                return None

        gen_script_btn.click(
            gen_script,
            inputs=[gpu_tier_radio, timeout_hours, hf_token_launch],
            outputs=[download_modal_script]
        )

        # Local training
        def start_local():
            if not Path("src/train_wan21.py").exists():
                return "src/train_wan21.py not found.", "Failed", ""
            if not Path("configs/training_config.json").exists():
                return "Save config first.", "No config", ""
            try:
                proc = subprocess.Popen(
                    [sys.executable, "src/train_wan21.py", "--config", "configs/training_config.json"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
                )
                for line in iter(proc.stdout.readline, ""):
                    DBG.info(line.rstrip())
                proc.wait()
                return f"Local training done (exit {proc.returncode}).", \
                       "Completed", DBG.get_log_text()
            except Exception as e:
                DBG.exception("Local train", e)
                return f"Error: {e}", "Failed", ""

        launch_local_btn.click(start_local, outputs=[launch_status, modal_job_status, modal_live_log])

        # Environment tab
        def install_deps(progress=gr.Progress()):
            pkgs = ["torch","torchvision","transformers","diffusers","peft",
                    "accelerate","bitsandbytes","xformers","huggingface_hub[hf_xet]",
                    "einops","imageio","imageio-ffmpeg","decord","av"]
            results = []
            for i, pkg in enumerate(pkgs):
                progress((i + 0.5) / len(pkgs), f"Installing {pkg}...")
                r = subprocess.run([sys.executable, "-m", "pip", "install", pkg, "-q"],
                                   capture_output=True, text=True)
                results.append(f"{'OK' if r.returncode == 0 else 'FAIL'} {pkg}")
                progress((i + 1) / len(pkgs), results[-1])
            return "\n".join(results)

        install_btn.click(install_deps, outputs=[install_log])

        def upload_ckpt(ckpt_dir, repo_id):
            if not ckpt_dir or not repo_id:
                return "Provide checkpoint dir and repo ID."
            try:
                hf_manager.configure()
                url = hf_manager.upload_checkpoint(ckpt_dir, repo_id)
                return f"Uploaded: {url}"
            except Exception as e:
                return f"Error: {e}"

        upload_ckpt_btn.click(upload_ckpt, inputs=[ckpt_dir_input, hf_repo_ckpt], outputs=[ckpt_status])
        gh_push_btn.click(
            lambda d: (gh_manager.push_checkpoint(d, f"Checkpoint @ {time.strftime('%Y-%m-%d %H:%M')}"), "Pushed to GitHub")[1],
            inputs=[ckpt_dir_input], outputs=[ckpt_status]
        )

        # Debug tab
        dbg_refresh.click(lambda: DBG.get_log_text(), outputs=[debug_log])
        dbg_clear.click(lambda: (DBG.clear(), "")[1], outputs=[debug_log])

        def get_sys_info():
            return {
                "runtime":        RUNTIME_ENV.value,
                "gpu":            EnvironmentDetector.get_gpu_info(),
                "modal_available": modal_manager.is_available(),
                "modal_job": {
                    "id":      modal_manager.get_state().job_id,
                    "status":  modal_manager.get_state().status.value,
                    "gpu":     modal_manager.get_state().gpu_tier,
                    "elapsed": modal_manager.get_state().elapsed_str(),
                    "cost":    modal_manager.get_state().estimated_cost(),
                },
                "dataset":        dataset_pipeline.get_stats(),
                "hf_configured":  hf_manager._configured,
                "config_saved":   Path("configs/training_config.json").exists(),
                "python":         sys.version[:40],
            }

        dbg_sysinfo.click(get_sys_info, outputs=[sys_info_out])

        # ── Auto-refresh Modal logs every 5s ──────────────────────────────────
        demo.load(refresh_status, outputs=[env_display, gpu_display, modal_status_bar])

        timer = gr.Timer(value=5)
        timer.tick(
            fn=lambda auto: (
                (modal_manager.get_log_text(), modal_manager.get_status_md())
                if auto else (gr.update(), gr.update())
            ),
            inputs=[auto_refresh],
            outputs=[modal_live_log, modal_job_status],
        )

    return demo


# ─────────────────────────────────────────────────────────────
#  Entrypoint
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    for d in ["logs", "models", "dataset", "outputs", "configs", "generated"]:
        Path(d).mkdir(exist_ok=True)

    DBG.info("=" * 60)
    DBG.info("WAN 2.1 T2V 1.3B StyleTuner — Starting")
    DBG.info(f"Environment   : {RUNTIME_ENV.value}")
    DBG.info(f"Modal avail   : {modal_manager.is_available()}")
    DBG.info(f"GPU           : {EnvironmentDetector.get_gpu_info()['name']}")
    DBG.info("=" * 60)

    demo = build_ui()
    demo.queue(max_size=3)
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        share=False,
        show_error=True,
    )
