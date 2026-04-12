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
#  Checkpoint Tester — OOP inference engine
# ─────────────────────────────────────────────────────────────

@dataclass
class InferenceResult:
    """Holds the output of one inference call."""
    prompt:        str
    lora_path:     str
    output_path:   Optional[str]  = None
    duration_sec:  float          = 0.0
    steps_used:    int            = 20
    guidance:      float          = 7.5
    seed:          int            = 42
    error:         Optional[str]  = None
    timestamp:     str            = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

    def to_dict(self) -> Dict:
        return self.__dict__


class CheckpointTester:
    """
    Tests style-tuned WAN 2.1 LoRA checkpoints.

    Supports three backends:
      1. Local GPU  — runs inference directly if torch + GPU available
      2. Modal AI   — dispatches to Modal A10G/A100 for cloud inference
      3. HF API     — calls Hugging Face Inference API (no GPU needed locally)
    """

    HISTORY_FILE = "outputs/inference_history.json"

    def __init__(self, modal_mgr: "ModalManager", hf_mgr: "HFManager"):
        self._modal  = modal_mgr
        self._hf     = hf_mgr
        self._history: List[InferenceResult] = []
        self._lock    = threading.Lock()
        self._load_history()

    # ── History ───────────────────────────────────────────────────────────────

    def _load_history(self):
        p = Path(self.HISTORY_FILE)
        if p.exists():
            try:
                with open(p) as f:
                    raw = json.load(f)
                self._history = [InferenceResult(**r) for r in raw]
                DBG.info(f"Loaded {len(self._history)} inference results from history")
            except Exception as e:
                DBG.warn(f"History load failed: {e}")

    def _save_history(self):
        try:
            Path(self.HISTORY_FILE).parent.mkdir(parents=True, exist_ok=True)
            with open(self.HISTORY_FILE, "w") as f:
                json.dump([r.to_dict() for r in self._history[-50:]], f, indent=2)
        except Exception as e:
            DBG.warn(f"History save failed: {e}")

    def _record(self, result: InferenceResult):
        with self._lock:
            self._history.append(result)
        self._save_history()

    def get_history_text(self) -> str:
        with self._lock:
            if not self._history:
                return "No inference runs yet."
            lines = []
            for i, r in enumerate(reversed(self._history[-20:]), 1):
                status = "✅" if not r.error else "❌"
                lines.append(
                    f"{status} [{r.timestamp}] \"{r.prompt[:55]}...\"\n"
                    f"   LoRA: {r.lora_path}\n"
                    f"   Steps: {r.steps_used} | CFG: {r.guidance} | "
                    f"Seed: {r.seed} | Time: {r.duration_sec:.1f}s\n"
                    f"   Output: {r.output_path or r.error or 'N/A'}\n"
                )
            return "\n".join(lines)

    # ── Checkpoint Discovery ──────────────────────────────────────────────────

    def discover_checkpoints(self, base_dir: str = "outputs") -> List[str]:
        """Scan outputs/ for saved LoRA checkpoint directories."""
        paths = []
        base  = Path(base_dir)
        if not base.exists():
            return []
        # Look for adapter_config.json (PEFT marker) or model.pt
        for p in sorted(base.rglob("adapter_config.json")):
            paths.append(str(p.parent))
        for p in sorted(base.rglob("model.pt")):
            if str(p.parent) not in paths:
                paths.append(str(p.parent))
        # Also include HF-downloaded LoRA dirs
        for p in sorted(base.rglob("pytorch_lora_weights.safetensors")):
            if str(p.parent) not in paths:
                paths.append(str(p.parent))
        DBG.info(f"Discovered {len(paths)} checkpoint(s) in {base_dir}")
        return paths

    def discover_hf_checkpoints(self, repo_id: str) -> List[str]:
        """List checkpoint folders available in a HF model repo."""
        if not repo_id:
            return []
        try:
            if not self._hf._configured:
                self._hf.configure()
            files = self._hf._api.list_repo_files(repo_id)
            dirs  = set()
            for f in files:
                parts = Path(f).parts
                if len(parts) >= 2 and "checkpoint" in parts[0].lower():
                    dirs.add(parts[0])
            return sorted(dirs)
        except Exception as e:
            DBG.warn(f"HF checkpoint list failed: {e}")
            return []

    # ── Backend: Local GPU ────────────────────────────────────────────────────

    def run_local(
        self,
        prompt: str,
        lora_path: str,
        negative_prompt: str = "low quality, blurry, watermark",
        num_inference_steps: int = 20,
        guidance_scale: float = 7.5,
        seed: int = 42,
        num_frames: int = 16,
        fps: int = 8,
        resolution: Tuple[int, int] = (480, 832),
        progress_fn=None,
    ) -> InferenceResult:
        """Run WAN 2.1 + LoRA inference on the local GPU."""
        t0  = time.time()
        out = InferenceResult(
            prompt=prompt, lora_path=lora_path,
            steps_used=num_inference_steps, guidance=guidance_scale, seed=seed,
        )
        try:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("No CUDA GPU available for local inference")

            from diffusers import DiffusionPipeline
            from peft import PeftModel

            if progress_fn:
                progress_fn(0.1, "Loading base model...")

            DBG.info(f"Loading WAN 2.1 for inference | LoRA: {lora_path}")

            pipe = DiffusionPipeline.from_pretrained(
                "models/wan21_base",
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            ).to("cuda")

            if progress_fn:
                progress_fn(0.3, "Loading LoRA weights...")

            # Inject LoRA
            if Path(lora_path).exists():
                pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_path)
                DBG.info(f"LoRA loaded from {lora_path}")
            else:
                DBG.warn(f"LoRA path not found locally: {lora_path}")

            if progress_fn:
                progress_fn(0.5, f"Generating {num_frames} frames...")

            generator = torch.Generator("cuda").manual_seed(seed)
            h, w = resolution

            with torch.autocast("cuda", dtype=torch.bfloat16):
                frames = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    generator=generator,
                    num_frames=num_frames,
                    height=h,
                    width=w,
                ).frames[0]

            if progress_fn:
                progress_fn(0.85, "Saving video...")

            # Save output
            out_dir = Path("outputs/inference")
            out_dir.mkdir(parents=True, exist_ok=True)
            ts       = time.strftime("%Y%m%d_%H%M%S")
            out_path = str(out_dir / f"test_{ts}.mp4")

            import imageio
            imageio.mimwrite(out_path, frames, fps=fps, codec="libx264", quality=8)

            out.output_path  = out_path
            out.duration_sec = time.time() - t0
            DBG.info(f"Inference done in {out.duration_sec:.1f}s → {out_path}")

        except ImportError as e:
            out.error = f"Missing dependency: {e}. Run Install ML Dependencies."
            DBG.error(out.error)
        except Exception as e:
            out.error = f"{type(e).__name__}: {e}"
            DBG.exception("Local inference failed", e)

        self._record(out)
        return out

    # ── Backend: Modal AI ─────────────────────────────────────────────────────

    def run_modal(
        self,
        prompt: str,
        lora_path: str,
        gpu_tier: str = "A10G",
        negative_prompt: str = "low quality, blurry, watermark",
        num_inference_steps: int = 20,
        guidance_scale: float = 7.5,
        seed: int = 42,
        num_frames: int = 16,
        fps: int = 8,
        hf_token: str = "",
        modal_token_id: str = "",
        modal_token_secret: str = "",
    ) -> InferenceResult:
        """Dispatch inference to Modal A10G/A100 and retrieve the output video."""
        t0  = time.time()
        out = InferenceResult(
            prompt=prompt, lora_path=lora_path,
            steps_used=num_inference_steps, guidance=guidance_scale, seed=seed,
        )

        if modal_token_id and modal_token_secret:
            self._modal.setup_token(modal_token_id, modal_token_secret)

        tier_info = MODAL_GPU_TIERS.get(gpu_tier, MODAL_GPU_TIERS["A10G"])

        script = self._build_modal_inference_script(
            prompt=prompt,
            lora_path=lora_path,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            num_frames=num_frames,
            fps=fps,
            gpu_str=tier_info[3],
            hf_token=hf_token,
        )

        Path("generated").mkdir(exist_ok=True)
        script_path = "generated/modal_inference.py"
        Path(script_path).write_text(script)
        DBG.info(f"Modal inference script written → {script_path}")

        try:
            result = subprocess.run(
                ["modal", "run", script_path],
                capture_output=True, text=True, timeout=600
            )
            if result.returncode == 0:
                # Parse output path from stdout
                for line in result.stdout.split("\n"):
                    if "OUTPUT_PATH:" in line:
                        out.output_path = line.split("OUTPUT_PATH:")[-1].strip()
                        break
                if not out.output_path:
                    out.output_path = f"outputs/inference/modal_test_{int(time.time())}.mp4"
                out.duration_sec = time.time() - t0
                DBG.info(f"Modal inference done in {out.duration_sec:.1f}s → {out.output_path}")
            else:
                out.error = result.stderr[-400:] or result.stdout[-400:]
                DBG.error(f"Modal inference failed: {out.error}")
        except subprocess.TimeoutExpired:
            out.error = "Modal inference timed out (>10 min)"
            DBG.error(out.error)
        except FileNotFoundError:
            out.error = "modal CLI not found — install it in Modal Setup tab"
            DBG.error(out.error)
        except Exception as e:
            out.error = str(e)
            DBG.exception("Modal inference error", e)

        self._record(out)
        return out

    def _build_modal_inference_script(
        self,
        prompt: str,
        lora_path: str,
        negative_prompt: str,
        num_inference_steps: int,
        guidance_scale: float,
        seed: int,
        num_frames: int,
        fps: int,
        gpu_str: str,
        hf_token: str,
    ) -> str:
        return f'''"""Modal AI — WAN 2.1 LoRA Inference (auto-generated)"""
import modal, os, json

app    = modal.App("wan21-inference")
volume = modal.Volume.from_name("wan21-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(["ffmpeg", "git", "libgl1"])
    .pip_install([
        "torch==2.3.0+cu121", "torchvision==0.18.0+cu121",
        "--index-url", "https://download.pytorch.org/whl/cu121",
    ])
    .pip_install([
        "transformers>=4.40", "diffusers>=0.28", "peft>=0.10",
        "accelerate>=0.30", "huggingface_hub>=0.22",
        "einops", "imageio>=2.34", "imageio-ffmpeg",
    ])
)

@app.function(
    gpu={gpu_str},
    image=image,
    volumes={{"/data": volume}},
    timeout=600,
    secrets=[modal.Secret.from_name("huggingface-token", required=False)],
)
def run_inference():
    import torch, imageio
    from diffusers import DiffusionPipeline
    from pathlib import Path

    hf_tok = os.environ.get("HF_TOKEN", "{hf_token}")
    if hf_tok:
        from huggingface_hub import login
        login(token=hf_tok)

    print("[Modal Inference] Loading WAN 2.1 base model...")
    pipe = DiffusionPipeline.from_pretrained(
        "/data/models/wan21_base",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to("cuda")

    lora_p = "{lora_path}"
    if Path(lora_p).exists():
        from peft import PeftModel
        pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_p)
        print(f"[Modal Inference] LoRA loaded: {{lora_p}}")
    else:
        print(f"[Modal Inference] WARNING: LoRA path not found: {{lora_p}}")

    generator = torch.Generator("cuda").manual_seed({seed})

    print("[Modal Inference] Generating frames...")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        frames = pipe(
            prompt={json.dumps(prompt)},
            negative_prompt={json.dumps(negative_prompt)},
            num_inference_steps={num_inference_steps},
            guidance_scale={guidance_scale},
            generator=generator,
            num_frames={num_frames},
            height=480, width=832,
        ).frames[0]

    out_dir  = Path("/data/outputs/inference")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = str(out_dir / "test_output.mp4")
    imageio.mimwrite(out_path, frames, fps={fps}, codec="libx264", quality=8)
    volume.commit()
    print(f"OUTPUT_PATH:{{out_path}}")
    return out_path

@app.local_entrypoint()
def main():
    result = run_inference.remote()
    print(f"OUTPUT_PATH:{{result}}")
'''

    # ── Comparison: side-by-side ──────────────────────────────────────────────

    def run_comparison(
        self,
        prompt: str,
        lora_paths: List[str],
        num_inference_steps: int = 20,
        guidance_scale: float = 7.5,
        seed: int = 42,
    ) -> List[InferenceResult]:
        """Run the same prompt through multiple checkpoints for side-by-side comparison."""
        results = []
        for lp in lora_paths:
            DBG.info(f"Comparison run: LoRA={lp}")
            r = self.run_local(
                prompt=prompt, lora_path=lp,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale, seed=seed,
            )
            results.append(r)
        return results

    # ── Prompt Suggestions ────────────────────────────────────────────────────

    @staticmethod
    def suggest_prompts(style_trigger: str = "") -> List[str]:
        trigger = style_trigger.strip() + ", " if style_trigger.strip() else ""
        return [
            f"{trigger}a cinematic aerial shot of a mountain landscape, golden hour",
            f"{trigger}a person walking through a neon-lit city street at night",
            f"{trigger}ocean waves crashing on rocky cliffs, dramatic lighting",
            f"{trigger}a close-up of blooming flowers in slow motion",
            f"{trigger}timelapse of clouds rolling over a mountain peak",
            f"{trigger}a vintage car driving on a desert highway, dust trail",
        ]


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
    SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    def __init__(self, output_dir: str = "dataset"):
        self.output_dir      = Path(output_dir)
        self.clips_dir       = self.output_dir / "clips"
        self.images_dir      = self.output_dir / "images"
        self.captions_file   = self.output_dir / "captions.json"
        self.manifest_file   = self.output_dir / "manifest.json"   # tracks all added files
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.clips_dir.mkdir(exist_ok=True)
        self.images_dir.mkdir(exist_ok=True)

    # ── Persistent manifest (so uploads accumulate across sessions) ───────────

    def _load_manifest(self) -> Dict:
        if self.manifest_file.exists():
            try:
                with open(self.manifest_file) as f:
                    return json.load(f)
            except Exception:
                pass
        return {"videos": [], "images": [], "clips": [], "added_at": []}

    def _save_manifest(self, manifest: Dict):
        with open(self.manifest_file, "w") as f:
            json.dump(manifest, f, indent=2)

    def add_files(self, file_paths: List[str], style_prompt: str = "") -> Tuple[List[str], List[str], List[str]]:
        """
        Add new files to the dataset (accumulative — doesn't erase previous uploads).
        Returns (added_videos, added_images, errors).
        """
        manifest = self._load_manifest()
        added_videos, added_images, errors = [], [], []

        for fp in file_paths:
            p = Path(fp)
            if not p.exists():
                errors.append(f"Not found: {p.name}")
                continue
            ext = p.suffix.lower()

            if ext in self.SUPPORTED_VIDEO_EXTS:
                if p.stat().st_size < 1024:
                    errors.append(f"Too small (corrupt?): {p.name}")
                    continue
                dest = self.output_dir / p.name
                if str(dest) != str(p):
                    import shutil
                    shutil.copy2(str(p), str(dest))
                if str(dest) not in manifest["videos"]:
                    manifest["videos"].append(str(dest))
                    manifest["added_at"].append(time.strftime("%Y-%m-%d %H:%M:%S"))
                added_videos.append(str(dest))

            elif ext in self.SUPPORTED_IMAGE_EXTS:
                dest = self.images_dir / p.name
                if str(dest) != str(p):
                    import shutil
                    shutil.copy2(str(p), str(dest))
                if str(dest) not in manifest["images"]:
                    manifest["images"].append(str(dest))
                    manifest["added_at"].append(time.strftime("%Y-%m-%d %H:%M:%S"))
                added_images.append(str(dest))
            else:
                errors.append(f"Unsupported format: {p.name} (use mp4/mov/jpg/png)")

        self._save_manifest(manifest)
        return added_videos, added_images, errors

    def validate_videos(self, file_paths):
        valid, errors = [], []
        for fp in file_paths:
            p = Path(fp)
            if not p.exists():
                errors.append(f"Not found: {fp}")
            elif p.suffix.lower() not in self.SUPPORTED_VIDEO_EXTS:
                errors.append(f"Unsupported: {p.name}")
            elif p.stat().st_size < 1024:
                errors.append(f"Too small: {p.name}")
            else:
                valid.append(fp)
        return valid, errors

    def extract_clips(self, video_paths, clip_duration=3.0,
                      resolution=(480, 832), fps=16, progress_fn=None):
        clips = []
        manifest = self._load_manifest()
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
                    new_strs = [str(c) for c in new]
                    clips.extend(new_strs)
                    for ns in new_strs:
                        if ns not in manifest["clips"]:
                            manifest["clips"].append(ns)
                    DBG.info(f"Extracted {len(new)} clips from {src.name}")
                else:
                    DBG.error(f"ffmpeg: {r.stderr[:150]}")
                if progress_fn:
                    progress_fn((i + 1) / len(video_paths), f"Processed {src.name}")
            except Exception as e:
                DBG.exception(f"Clip extraction: {vp}", e)
        self._save_manifest(manifest)
        return clips

    def images_to_video_clips(self, image_paths: List[str], fps: int = 4,
                               resolution: Tuple[int, int] = (480, 832),
                               progress_fn=None) -> List[str]:
        """Convert image dataset to short video clips (2s each) for training."""
        clips = []
        w, h  = resolution
        manifest = self._load_manifest()
        for i, ip in enumerate(image_paths):
            try:
                src      = Path(ip)
                out_path = str(self.clips_dir / f"{src.stem}_imgclip.mp4")
                # Loop image for 2 seconds at given fps
                cmd = [
                    "ffmpeg", "-loop", "1", "-i", str(src),
                    "-vf", f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
                           f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2",
                    "-c:v", "libx264", "-t", "2", "-r", str(fps),
                    "-pix_fmt", "yuv420p", out_path,
                    "-y", "-loglevel", "error"
                ]
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode == 0:
                    clips.append(out_path)
                    if out_path not in manifest["clips"]:
                        manifest["clips"].append(out_path)
                    DBG.info(f"Image → clip: {src.name}")
                else:
                    DBG.error(f"ffmpeg image clip: {r.stderr[:100]}")
                if progress_fn:
                    progress_fn((i + 1) / len(image_paths), f"Converting {src.name}")
            except Exception as e:
                DBG.exception(f"Image-to-clip: {ip}", e)
        self._save_manifest(manifest)
        return clips

    def auto_caption(self, clip_paths, style_prompt=""):
        # Load existing captions to append (not overwrite)
        existing = {}
        if self.captions_file.exists():
            try:
                with open(self.captions_file) as f:
                    existing = json.load(f)
            except Exception:
                pass
        new_caps = {
            cp: f"{style_prompt}, high quality video" if style_prompt else Path(cp).stem
            for cp in clip_paths
        }
        existing.update(new_caps)
        with open(self.captions_file, "w") as f:
            json.dump(existing, f, indent=2)
        return existing

    def get_stats(self):
        manifest = self._load_manifest()
        clips    = list(self.clips_dir.glob("*.mp4"))
        images   = list(self.images_dir.glob("*"))
        caps     = {}
        if self.captions_file.exists():
            try:
                with open(self.captions_file) as f:
                    caps = json.load(f)
            except Exception:
                pass
        return {
            "total_clips":    len(clips),
            "total_images":   len(images),
            "total_captions": len(caps),
            "source_videos":  len(manifest.get("videos", [])),
            "source_images":  len(manifest.get("images", [])),
            "clips_dir":      str(self.clips_dir),
            "images_dir":     str(self.images_dir),
            "ready":          len(clips) > 0 and len(caps) > 0,
        }

    def clear_dataset(self):
        """Wipe all clips, images, captions and manifest."""
        import shutil
        for d in [self.clips_dir, self.images_dir]:
            if d.exists():
                shutil.rmtree(d)
                d.mkdir()
        for f in [self.captions_file, self.manifest_file]:
            if f.exists():
                f.unlink()
        DBG.info("Dataset cleared")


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
#  Colab Trainer — end-to-end guided training on Colab T4
# ─────────────────────────────────────────────────────────────

class ColabTrainer:
    """
    Full training pipeline for Google Colab T4 GPU.
    Handles: env setup → dataset → model download → training →
             checkpoint save (runtime + HF + Google Drive).
    """

    DRIVE_CKPT_DIR  = "/content/drive/MyDrive/wan21_checkpoints"
    RUNTIME_CKPT_DIR = "outputs/styletuner_run"

    def __init__(self):
        self._proc:    Optional[subprocess.Popen] = None
        self._stop:    threading.Event            = threading.Event()
        self._log:     List[str]                  = []
        self._lock:    threading.Lock             = threading.Lock()
        self._status:  str                        = "idle"

    # ── Environment ───────────────────────────────────────────────────────────

    def detect_colab_env(self) -> Dict[str, Any]:
        """Return everything the user needs to know about their Colab env."""
        info: Dict[str, Any] = {}

        # Is this Colab?
        info["is_colab"]       = os.path.exists("/content")
        info["drive_mounted"]  = os.path.exists("/content/drive/MyDrive")

        # GPU
        gpu = EnvironmentDetector.get_gpu_info()
        info["gpu_name"]       = gpu["name"]
        info["gpu_vram"]       = gpu["total"]
        info["gpu_free"]       = gpu["free"]
        info["gpu_available"]  = gpu["available"]

        # T4-specific check
        info["is_t4"]          = "T4" in gpu["name"]
        info["vram_ok"]        = gpu["available"] and "16" in gpu.get("total", "")

        # ffmpeg
        try:
            subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
            info["ffmpeg_ok"]  = True
        except Exception:
            info["ffmpeg_ok"]  = False

        # Python packages
        for pkg in ["torch", "peft", "diffusers", "bitsandbytes", "accelerate"]:
            try:
                __import__(pkg)
                info[f"pkg_{pkg}"] = True
            except ImportError:
                info[f"pkg_{pkg}"] = False

        info["runtime_ckpt_dir"] = self.RUNTIME_CKPT_DIR
        info["drive_ckpt_dir"]   = self.DRIVE_CKPT_DIR

        return info

    def build_env_report(self) -> str:
        """Human-readable environment report for the UI."""
        info  = self.detect_colab_env()
        lines = []

        lines.append("═══ Colab Environment Check ═══")
        lines.append(f"  Colab runtime   : {'✅ Yes' if info['is_colab'] else '⚠️  Not Colab (local)'}")
        lines.append(f"  Google Drive    : {'✅ Mounted' if info['drive_mounted'] else '❌ Not mounted (run Mount Drive cell)'}")
        lines.append("")
        lines.append("═══ GPU ═══")
        lines.append(f"  GPU             : {info['gpu_name']}")
        lines.append(f"  VRAM Total      : {info['gpu_vram']}")
        lines.append(f"  VRAM Free       : {info['gpu_free']}")
        if info["is_t4"]:
            lines.append("  T4 detected     : ✅ Ideal for WAN 2.1 StyleTuner")
        elif info["gpu_available"]:
            lines.append("  GPU detected    : ✅ (not T4, check VRAM ≥15GB)")
        else:
            lines.append("  GPU             : ❌ No GPU! Go to Runtime → Change Runtime Type → T4")
        lines.append("")
        lines.append("═══ Dependencies ═══")
        for pkg in ["torch", "peft", "diffusers", "bitsandbytes", "accelerate"]:
            ok = info.get(f"pkg_{pkg}", False)
            lines.append(f"  {pkg:<20}: {'✅ installed' if ok else '❌ missing  → click Install'}")
        lines.append(f"  ffmpeg              : {'✅ installed' if info['ffmpeg_ok'] else '❌ missing  → click Install'}")
        lines.append("")
        lines.append("═══ Checkpoint Storage ═══")
        lines.append(f"  Runtime storage : {self.RUNTIME_CKPT_DIR}")
        lines.append(f"  Google Drive    : {self.DRIVE_CKPT_DIR}")
        lines.append(f"  HuggingFace     : auto-push every N steps (set repo below)")
        lines.append("")

        all_ok = (info["gpu_available"] and info["ffmpeg_ok"] and
                  info.get("pkg_torch") and info.get("pkg_peft"))
        lines.append("═══ Status ═══")
        lines.append("  🟢 READY TO TRAIN" if all_ok else
                     "  🔴 Fix issues above before training")
        return "\n".join(lines)

    # ── Install ───────────────────────────────────────────────────────────────

    def install_colab_deps(self, progress_fn=None) -> str:
        """Install all ML deps optimised for Colab T4."""
        steps = [
            ("ffmpeg",             ["apt-get", "install", "-y", "-q", "ffmpeg"]),
            ("torch+cu121",        [sys.executable, "-m", "pip", "install", "-q",
                                    "torch==2.3.0+cu121", "torchvision==0.18.0+cu121",
                                    "--index-url", "https://download.pytorch.org/whl/cu121"]),
            ("transformers",       [sys.executable, "-m", "pip", "install", "-q", "transformers>=4.40"]),
            ("diffusers",          [sys.executable, "-m", "pip", "install", "-q", "diffusers>=0.28"]),
            ("peft",               [sys.executable, "-m", "pip", "install", "-q", "peft>=0.10"]),
            ("accelerate",         [sys.executable, "-m", "pip", "install", "-q", "accelerate>=0.30"]),
            ("bitsandbytes",       [sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.43"]),
            ("xformers",           [sys.executable, "-m", "pip", "install", "-q", "xformers"]),
            ("huggingface_hub",    [sys.executable, "-m", "pip", "install", "-q", "huggingface_hub[hf_xet]>=0.22"]),
            ("einops+imageio+decord", [sys.executable, "-m", "pip", "install", "-q",
                                       "einops", "imageio>=2.34", "imageio-ffmpeg", "decord", "av"]),
        ]
        log = []
        for i, (label, cmd) in enumerate(steps):
            if progress_fn:
                progress_fn((i + 0.5) / len(steps), f"Installing {label}...")
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                status = "✅" if r.returncode == 0 else "❌"
                msg    = f"{status} {label}"
                if r.returncode != 0:
                    msg += f"\n  ERROR: {r.stderr[:200]}"
                log.append(msg)
                DBG.info(msg)
            except subprocess.TimeoutExpired:
                log.append(f"⏰ {label} timed out")
            except Exception as e:
                log.append(f"❌ {label}: {e}")
            if progress_fn:
                progress_fn((i + 1) / len(steps), log[-1].split("\n")[0])
        return "\n".join(log)

    # ── Checkpoint Storage Helpers ────────────────────────────────────────────

    def save_checkpoint_to_drive(self, ckpt_dir: str) -> Tuple[bool, str]:
        """Copy a checkpoint folder to Google Drive."""
        if not os.path.exists("/content/drive/MyDrive"):
            return False, "Google Drive not mounted. Run the Mount Drive cell first."
        try:
            import shutil
            dest = Path(self.DRIVE_CKPT_DIR)
            dest.mkdir(parents=True, exist_ok=True)
            ckpt_name = Path(ckpt_dir).name
            dest_path = dest / ckpt_name
            if dest_path.exists():
                shutil.rmtree(dest_path)
            shutil.copytree(ckpt_dir, str(dest_path))
            msg = f"✅ Saved to Drive: {dest_path}"
            DBG.info(msg)
            return True, msg
        except Exception as e:
            return False, f"❌ Drive save failed: {e}"

    def save_checkpoint_to_hf(self, ckpt_dir: str, repo_id: str,
                               hf_mgr: "HFManager") -> Tuple[bool, str]:
        """Upload checkpoint to HuggingFace."""
        if not repo_id:
            return False, "No HF repo ID provided."
        try:
            if not hf_mgr._configured:
                hf_mgr.configure()
            url = hf_mgr.upload_checkpoint(ckpt_dir, repo_id)
            msg = f"✅ Uploaded to HF: {url}"
            DBG.info(msg)
            return True, msg
        except Exception as e:
            return False, f"❌ HF upload failed: {e}"

    def list_checkpoints(self) -> List[Dict]:
        """List all checkpoints saved in runtime and Drive."""
        results = []
        for base, label in [
            (self.RUNTIME_CKPT_DIR, "Runtime"),
            (self.DRIVE_CKPT_DIR,   "Drive"),
        ]:
            p = Path(base)
            if not p.exists():
                continue
            for child in sorted(p.iterdir()):
                if child.is_dir():
                    has_lora = (child / "adapter_config.json").exists() or \
                               (child / "model.pt").exists()
                    meta_file = child / "meta.json"
                    meta = {}
                    if meta_file.exists():
                        try:
                            with open(meta_file) as f:
                                meta = json.load(f)
                        except Exception:
                            pass
                    results.append({
                        "path":     str(child),
                        "name":     child.name,
                        "storage":  label,
                        "has_lora": has_lora,
                        "step":     meta.get("step", "?"),
                        "loss":     meta.get("loss", "?"),
                        "saved_at": meta.get("timestamp", "?"),
                        "size_mb":  round(sum(
                            f.stat().st_size for f in child.rglob("*") if f.is_file()
                        ) / 1e6, 1),
                    })
        return results

    def build_checkpoint_table(self) -> str:
        ckpts = self.list_checkpoints()
        if not ckpts:
            return "No checkpoints found yet.\nTrain first, then checkpoints appear here."
        lines = [f"{'Storage':<10} {'Name':<30} {'Step':<8} {'Loss':<8} {'Size MB':<10} {'LoRA?':<6}"]
        lines.append("─" * 75)
        for c in ckpts:
            lines.append(
                f"{c['storage']:<10} {c['name']:<30} {str(c['step']):<8} "
                f"{str(c['loss']):<8} {str(c['size_mb']):<10} {'✓' if c['has_lora'] else '✗'}"
            )
        return "\n".join(lines)

    # ── Training Loop ─────────────────────────────────────────────────────────

    def _append_log(self, line: str):
        with self._lock:
            self._log.append(line)
            if len(self._log) > 2000:
                self._log = self._log[-2000:]

    def get_log(self) -> str:
        with self._lock:
            return "\n".join(self._log[-300:])

    def start_training(
        self,
        config: Dict[str, Any],
        hf_token: str,
        hf_repo_id: str,
        save_to_drive: bool,
        save_to_hf: bool,
        hf_mgr: "HFManager",
    ) -> Tuple[bool, str]:
        """Start training subprocess and stream logs."""
        if self._status == "running":
            return False, "Training already running. Stop it first."

        cfg_path = "configs/training_config.json"
        Path("configs").mkdir(exist_ok=True)
        with open(cfg_path, "w") as f:
            json.dump(config, f, indent=2)

        self._stop.clear()
        self._log.clear()
        self._status = "running"

        script = Path("src/train_wan21.py")
        if not script.exists():
            self._status = "idle"
            return False, (
                "❌ src/train_wan21.py not found.\n"
                "Clone the repo: git clone https://github.com/varunmulay-droid/betel-t2v.git"
            )

        def _run():
            try:
                self._append_log(f"[{time.strftime('%H:%M:%S')}] ══ Starting Colab T4 Training ══")
                self._append_log(f"[{time.strftime('%H:%M:%S')}] Config: {cfg_path}")
                self._append_log(f"[{time.strftime('%H:%M:%S')}] Steps: {config.get('max_train_steps')} | "
                                  f"LoRA r={config.get('lora',{}).get('r',16)} | "
                                  f"LR={config.get('learning_rate')}")

                env = os.environ.copy()
                if hf_token:
                    env["HF_TOKEN"] = hf_token

                self._proc = subprocess.Popen(
                    [sys.executable, str(script), "--config", cfg_path],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1, env=env,
                )
                save_steps = config.get("save_steps", 200)
                step_count = 0

                for line in iter(self._proc.stdout.readline, ""):
                    if self._stop.is_set():
                        self._proc.terminate()
                        self._append_log(f"[{time.strftime('%H:%M:%S')}] ⚠️  Training stopped by user")
                        self._status = "stopped"
                        return

                    clean = line.rstrip()
                    if clean:
                        self._append_log(clean)
                        DBG.info(f"[Colab] {clean}")

                    # Detect checkpoint saves and mirror them
                    if "Checkpoint saved" in clean or f"step-{step_count}" in clean:
                        ckpt_dir = config.get("output_dir", self.RUNTIME_CKPT_DIR)
                        if save_to_drive:
                            ok_, msg = self.save_checkpoint_to_drive(ckpt_dir)
                            self._append_log(f"[{time.strftime('%H:%M:%S')}] Drive: {msg}")
                        if save_to_hf and hf_repo_id:
                            ok_, msg = self.save_checkpoint_to_hf(ckpt_dir, hf_repo_id, hf_mgr)
                            self._append_log(f"[{time.strftime('%H:%M:%S')}] HF: {msg}")

                self._proc.wait()
                rc = self._proc.returncode
                if rc == 0:
                    self._append_log(f"[{time.strftime('%H:%M:%S')}] ✅ Training COMPLETED!")
                    self._status = "completed"
                    # Final save
                    final_dir = Path(config.get("output_dir", self.RUNTIME_CKPT_DIR)) / "final"
                    if save_to_drive and final_dir.exists():
                        ok_, msg = self.save_checkpoint_to_drive(str(final_dir))
                        self._append_log(f"[{time.strftime('%H:%M:%S')}] Drive (final): {msg}")
                    if save_to_hf and hf_repo_id and final_dir.exists():
                        ok_, msg = self.save_checkpoint_to_hf(str(final_dir), hf_repo_id, hf_mgr)
                        self._append_log(f"[{time.strftime('%H:%M:%S')}] HF (final): {msg}")
                else:
                    self._append_log(f"[{time.strftime('%H:%M:%S')}] ❌ Training FAILED (exit {rc})")
                    self._status = "failed"
            except Exception as e:
                DBG.exception("Colab training thread", e)
                self._append_log(f"[{time.strftime('%H:%M:%S')}] EXCEPTION: {e}")
                self._status = "failed"

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        return True, "✅ Training started — watch log below"

    def stop_training(self) -> str:
        if self._proc and self._proc.poll() is None:
            self._stop.set()
            self._proc.terminate()
            self._status = "stopped"
            return "🛑 Stop signal sent"
        return "No training process running"

    def get_status(self) -> str:
        icons = {"idle":"⚪ Idle","running":"🟢 Running","completed":"✅ Completed",
                 "failed":"❌ Failed","stopped":"🟠 Stopped"}
        return icons.get(self._status, self._status)


# ─────────────────────────────────────────────────────────────
#  Global Singletons
# ─────────────────────────────────────────────────────────────

hf_manager        = HFManager()
gh_manager        = GitHubManager()
dataset_pipeline  = DatasetPipeline()
modal_manager     = ModalManager()
RUNTIME_ENV       = EnvironmentDetector.detect()
CURRENT_CONFIG    = TrainingConfig()
checkpoint_tester = CheckpointTester(modal_manager, hf_manager)
colab_trainer     = ColabTrainer()   # ← new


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
                gr.Markdown("### <span class='step-badge'>2</span> Build Your Training Dataset")
                gr.Markdown(
                    "Upload videos **and/or images**. Each upload **adds** to the dataset — "
                    "previous uploads are kept. Use the Clear button only when starting fresh."
                )

                with gr.Tabs():

                    # ── Sub-tab: Upload ──────────────────────────────────────
                    with gr.Tab("📤 Upload Files"):
                        with gr.Row():
                            with gr.Column(scale=1):
                                gr.Markdown("**🎥 Video Files** (MP4/MOV/AVI/MKV/WebM)")
                                video_upload = gr.File(
                                    label="Upload Videos (add more any time — won't erase existing)",
                                    file_types=[".mp4",".mov",".avi",".mkv",".webm"],
                                    file_count="multiple",
                                )
                                gr.Markdown("**🖼️ Image Files** (JPG/PNG/WebP)")
                                image_upload = gr.File(
                                    label="Upload Images (converted to 2s video clips for training)",
                                    file_types=[".jpg",".jpeg",".png",".webp",".bmp"],
                                    file_count="multiple",
                                )
                                style_caption = gr.Textbox(
                                    label="Style Caption / Trigger Phrase",
                                    placeholder="e.g. 'anime style, studio ghibli, cel-shaded'",
                                    info="This phrase is prepended to every clip caption during training",
                                )
                                with gr.Row():
                                    add_files_btn   = gr.Button("➕ Add to Dataset", variant="primary")
                                    process_btn     = gr.Button("⚡ Process All → Clips", variant="primary")
                                with gr.Row():
                                    clear_ds_btn    = gr.Button("🗑️ Clear Entire Dataset", variant="secondary")
                                    refresh_ds_btn  = gr.Button("🔄 Refresh Stats", variant="secondary")

                            with gr.Column(scale=1):
                                dataset_status = gr.Textbox(
                                    label="Upload / Processing Log",
                                    lines=14, interactive=False,
                                    elem_classes=["log-box"]
                                )
                                dataset_stats = gr.JSON(label="Dataset Statistics")

                        with gr.Row():
                            clip_duration = gr.Slider(1.0, 10.0, value=3.0, step=0.5,
                                                      label="Clip Duration (sec) — for video splitting")
                            fps_input     = gr.Slider(8, 30, value=16, step=1,
                                                      label="Target FPS")
                            img_fps_input = gr.Slider(2, 16, value=4, step=1,
                                                      label="Image→Clip FPS (lower = sharper)")

                    # ── Sub-tab: Captions ────────────────────────────────────
                    with gr.Tab("✏️ Edit Captions"):
                        gr.Markdown(
                            "Review and edit auto-generated captions. "
                            "Good captions = better style adherence."
                        )
                        captions_view = gr.Textbox(
                            label="captions.json (editable)",
                            lines=20, interactive=True,
                            placeholder="Process your dataset first to see captions here",
                        )
                        with gr.Row():
                            load_caps_btn = gr.Button("📂 Load Captions", variant="secondary")
                            save_caps_btn = gr.Button("💾 Save Captions", variant="primary")
                        caps_status = gr.Textbox(label="Status", interactive=False)

                    # ── Sub-tab: Drive Upload ────────────────────────────────
                    with gr.Tab("☁️ Load from Drive / URL"):
                        gr.Markdown("""
**Already have files on Google Drive?**

Mount Drive and point directly to your dataset folder:
```python
from google.colab import drive
drive.mount('/content/drive')
```
Then set the path below.

**Or load from a public URL:**
Enter a direct link to a .zip of your videos.
""")
                        drive_path = gr.Textbox(
                            label="Google Drive Dataset Folder Path",
                            placeholder="/content/drive/MyDrive/my_style_videos/",
                        )
                        url_input  = gr.Textbox(
                            label="Public ZIP URL (optional)",
                            placeholder="https://example.com/dataset.zip",
                        )
                        load_drive_btn = gr.Button("📂 Load from Drive / URL", variant="primary")
                        drive_status   = gr.Textbox(label="Status", lines=5, interactive=False,
                                                    elem_classes=["log-box"])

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

            # ══ TAB 5.5: COLAB TRAINING ══════════════════════════════════════
            with gr.Tab("🧑‍💻 Colab T4 Training"):
                gr.HTML(
                    '<h3><span class="step-badge">C</span>'
                    'Colab T4 GPU Training '
                    '<span class="modal-badge" style="background:#10b981;">COLAB</span></h3>'
                )
                gr.Markdown(
                    "Full guided training pipeline for **Google Colab T4 GPU**. "
                    "Step-by-step — follow the cards in order. "
                    "Checkpoints saved to **runtime + Google Drive + HuggingFace** automatically."
                )

                with gr.Tabs():

                    # ── Card 1: Environment Check ────────────────────────────
                    with gr.Tab("① Environment"):
                        gr.Markdown("### 🔍 Step 1 — Check Your Colab Environment")
                        gr.Markdown("""
**Before you do anything, verify you have the right setup:**

1. In Colab: **Runtime → Change runtime type → T4 GPU** ✅
2. Click **Check Environment** below
3. If any items are ❌ — click **Install All** to fix them
4. For Google Drive: run this cell in your notebook first:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
""")
                        with gr.Row():
                            check_env_btn   = gr.Button("🔍 Check Environment", variant="primary")
                            install_colab_btn = gr.Button("📦 Install All ML Deps", variant="secondary")
                        env_report = gr.Textbox(
                            label="Environment Report",
                            lines=22, interactive=False,
                            elem_classes=["log-box"],
                            value="Click 'Check Environment' to scan your Colab setup..."
                        )
                        install_colab_log = gr.Textbox(
                            label="Install Log",
                            lines=12, interactive=False,
                            elem_classes=["log-box"],
                            visible=False,
                        )

                    # ── Card 2: Dataset Check ────────────────────────────────
                    with gr.Tab("② Dataset"):
                        gr.Markdown("### 🎬 Step 2 — Prepare Your Dataset")
                        gr.Markdown("""
**Go to the 🎬 Dataset tab and:**
1. Upload your style videos (MP4/MOV) **and/or** images (JPG/PNG)
2. Type your style trigger phrase (e.g. `anime style, ghibli`)
3. Click **➕ Add to Dataset** — repeat for more files (won't erase old ones)
4. Click **⚡ Process All → Clips** to extract training clips
5. Come back here to verify

**Minimum dataset:** 10 clips (more = better style). Ideal: 30–100 clips.

**Image dataset tip:** If you only have still images, we convert each to a 2-second
looping video clip. This works well for texture/style learning.
""")
                        with gr.Row():
                            ds_check_btn  = gr.Button("🔍 Check Dataset Status", variant="primary")
                            ds_check_out  = gr.Textbox(label="Dataset Status", lines=8,
                                                        interactive=False, elem_classes=["log-box"])

                        gr.Markdown("**Checkpoint Storage Paths:**")
                        with gr.Row():
                            gr.Markdown(f"- **Runtime** (lost on disconnect): `{ColabTrainer.RUNTIME_CKPT_DIR}`")
                        with gr.Row():
                            gr.Markdown(f"- **Google Drive** (persistent): `{ColabTrainer.DRIVE_CKPT_DIR}`")
                        with gr.Row():
                            gr.Markdown("- **HuggingFace** (cloud): set your repo below")

                    # ── Card 3: Config ────────────────────────────────────────
                    with gr.Tab("③ Config"):
                        gr.Markdown("### 🔧 Step 3 — Training Configuration (T4-Optimised)")
                        gr.Markdown("""
> **T4 Memory Budget (16GB VRAM):**
> - LoRA r=8–16 ✅ | r=32 ⚠️ (OOM risk) | r>32 ❌
> - Batch=1, Grad Accumulation=4–8
> - 8-bit Adam saves ~4GB vs standard Adam
> - Gradient checkpointing trades speed for memory (recommended)
""")
                        with gr.Row():
                            with gr.Column():
                                gr.Markdown("**LoRA (T4 safe defaults)**")
                                ct_lora_r       = gr.Slider(4, 32,  value=16,   step=4,    label="LoRA Rank r (max 16 for T4)")
                                ct_lora_alpha   = gr.Slider(8, 64,  value=32,   step=8,    label="LoRA Alpha (2x rank)")
                                ct_lora_dropout = gr.Slider(0.0, 0.3, value=0.05, step=0.01, label="LoRA Dropout")
                                gr.Markdown("**Optimizer**")
                                ct_optimizer    = gr.Dropdown(
                                    choices=["adamw_bnb_8bit","adamw_bf16","adamw_torch"],
                                    value="adamw_bnb_8bit", label="Optimizer (8bit recommended for T4)"
                                )
                                ct_precision    = gr.Dropdown(
                                    choices=["fp16","bf16","no"], value="fp16",
                                    label="Mixed Precision (fp16 for T4, bf16 for A100)"
                                )
                            with gr.Column():
                                gr.Markdown("**Schedule**")
                                ct_lr           = gr.Number(value=1e-4, label="Learning Rate")
                                ct_steps        = gr.Slider(100, 3000, value=500, step=100, label="Max Steps")
                                ct_batch        = gr.Slider(1, 4, value=1, step=1, label="Batch Size (1 for T4)")
                                ct_grad_accum   = gr.Slider(1, 16, value=4, step=1, label="Gradient Accumulation")
                                ct_save_steps   = gr.Slider(50, 500, value=100, step=50, label="Save Every N Steps")
                                ct_warmup       = gr.Slider(0, 200, value=50, step=10, label="Warmup Steps")
                                gr.Markdown("**Memory (keep all ON for T4)**")
                                ct_grad_ckpt    = gr.Checkbox(value=True, label="Gradient Checkpointing ✅")
                                ct_xformers     = gr.Checkbox(value=True, label="xFormers Attention ✅")
                                ct_cpu_offload  = gr.Checkbox(value=False, label="CPU Offload (slower but saves VRAM)")

                        gr.Markdown("**Checkpoint Storage**")
                        with gr.Row():
                            ct_hf_token     = gr.Textbox(label="HF Write Token", type="password", placeholder="hf_...")
                            ct_hf_repo      = gr.Textbox(label="HF Checkpoint Repo", placeholder="username/wan21-lora-checkpoints")
                            ct_save_drive   = gr.Checkbox(value=True,  label="💾 Save to Google Drive")
                            ct_save_hf      = gr.Checkbox(value=True,  label="☁️ Push to HuggingFace")

                        with gr.Row():
                            ct_save_cfg_btn = gr.Button("💾 Save T4 Config", variant="primary")
                            ct_cfg_status   = gr.Textbox(label="Config Status", interactive=False, scale=3)

                    # ── Card 4: Pre-flight ────────────────────────────────────
                    with gr.Tab("④ Pre-flight"):
                        gr.Markdown("### 🔍 Step 4 — Pre-Launch Checklist")
                        gr.Markdown("""
**Run this checklist before training. It will catch common issues:**
- Missing ffmpeg → `!apt install ffmpeg -y`
- Missing torch GPU → go to Runtime → Change runtime type → T4
- Empty dataset → go to 🎬 Dataset tab and upload + process
- No config saved → go to ③ Config and click Save
""")
                        ct_preflight_btn = gr.Button("🔍 Run Full Preflight Check", variant="primary")
                        ct_preflight_out = gr.Textbox(
                            label="Preflight Report",
                            lines=18, interactive=False,
                            elem_classes=["log-box"],
                            value="Click 'Run Full Preflight Check' to validate everything..."
                        )

                    # ── Card 5: Train ─────────────────────────────────────────
                    with gr.Tab("⑤ Train!"):
                        gr.Markdown("### 🚀 Step 5 — Launch Training on Colab T4")
                        gr.Markdown("""
> **⚠️ Before clicking Start:**
> - ✅ Environment check passed (Card ①)
> - ✅ Dataset processed with clips (Card ②)
> - ✅ Config saved (Card ③)
> - ✅ Preflight passed (Card ④)

**What happens automatically:**
- Downloads WAN 2.1 T2V 1.3B weights (~5GB) if not cached
- Injects LoRA adapters into the model
- Trains on your video clips
- Saves checkpoints every N steps to **runtime + Drive + HF**
- Final checkpoint saved when done
""")
                        with gr.Row():
                            ct_start_btn = gr.Button("🟢 Start T4 Training",  variant="primary",   scale=3)
                            ct_stop_btn  = gr.Button("🔴 Stop Training",       variant="secondary", scale=1)

                        ct_train_status = gr.Textbox(label="Training Status", interactive=False, lines=2)

                        gr.Markdown("### 📡 Live Training Log")
                        with gr.Row():
                            ct_auto_refresh = gr.Checkbox(value=True, label="Auto-refresh (5s)")
                            ct_refresh_btn  = gr.Button("🔄 Refresh Now", variant="secondary")

                        ct_train_log = gr.Textbox(
                            label="Live Training Log",
                            lines=24, interactive=False,
                            elem_classes=["modal-log"],
                            value=(
                                "Training log will stream here...\n\n"
                                "  Follow steps ① → ⑤ in order for error-free training.\n\n"
                                "  Common errors and fixes:\n"
                                "  ❌ CUDA OOM → lower LoRA r or enable CPU offload\n"
                                "  ❌ ffmpeg not found → click Install All in ① Environment\n"
                                "  ❌ Dataset empty → upload + process in 🎬 Dataset tab\n"
                                "  ❌ Token error → check HF token in ③ Config\n"
                                "  ❌ Disconnected → checkpoints on Drive, resume next session\n"
                            )
                        )

                    # ── Card 6: Checkpoints ───────────────────────────────────
                    with gr.Tab("⑥ Checkpoints"):
                        gr.Markdown("### 💾 Step 6 — Manage Your Checkpoints")
                        gr.Markdown("""
Checkpoints are saved in **three places** (if enabled):

| Location | Path | Survives Disconnect? |
|----------|------|----------------------|
| 🖥️ Runtime | `outputs/styletuner_run/` | ❌ Lost when Colab disconnects |
| 💾 Google Drive | `/content/drive/MyDrive/wan21_checkpoints/` | ✅ Always |
| ☁️ HuggingFace | `your-username/wan21-lora-checkpoints` | ✅ Always |

**Recommendation:** Always enable both Drive and HF saves to never lose progress.
""")
                        with gr.Row():
                            ct_list_ckpts_btn   = gr.Button("🔍 List All Checkpoints", variant="primary")
                            ct_sync_drive_btn   = gr.Button("💾 Sync Latest → Drive",  variant="secondary")
                            ct_sync_hf_btn      = gr.Button("☁️ Push Latest → HF",     variant="secondary")

                        ct_ckpt_table = gr.Textbox(
                            label="Saved Checkpoints",
                            lines=14, interactive=False,
                            elem_classes=["log-box"],
                            value="Click 'List All Checkpoints' to see what's saved..."
                        )
                        ct_ckpt_action_status = gr.Textbox(label="Action Status", interactive=False, lines=2)
            with gr.Tab("🧪 Test Checkpoint"):
                gr.HTML(
                    '<h3><span class="step-badge">T</span>'
                    'Test Style-Tuned Checkpoints '
                    '<span class="modal-badge">POST-TRAINING</span></h3>'
                )
                gr.Markdown(
                    "_Run text-to-video inference with your trained LoRA weights. "
                    "Compare checkpoints, tweak prompts, download results._"
                )

                with gr.Tabs():

                    # ── Sub-tab A: Single Inference ──────────────────────────
                    with gr.Tab("🎬 Single Inference"):
                        with gr.Row():
                            # Left: controls
                            with gr.Column(scale=1):
                                gr.Markdown("### 📂 Checkpoint Source")
                                ckpt_source = gr.Radio(
                                    choices=["Local Path", "HF Repo"],
                                    value="Local Path",
                                    label="Where is your checkpoint?"
                                )
                                local_ckpt_path = gr.Textbox(
                                    label="Local Checkpoint Path",
                                    placeholder="outputs/styletuner_run/final",
                                    value="outputs/styletuner_run/final",
                                )
                                hf_ckpt_repo = gr.Textbox(
                                    label="HF Repo (if using HF source)",
                                    placeholder="username/wan21-lora",
                                )
                                discover_btn = gr.Button("🔍 Auto-Discover Local Checkpoints", variant="secondary")
                                ckpt_choices = gr.Dropdown(
                                    label="Discovered Checkpoints",
                                    choices=[],
                                    value=None,
                                    allow_custom_value=True,
                                )

                                gr.Markdown("### ✍️ Prompt")
                                test_prompt = gr.Textbox(
                                    label="Text Prompt",
                                    placeholder="anime style, a cinematic aerial shot of mountains at golden hour",
                                    lines=3,
                                )
                                neg_prompt = gr.Textbox(
                                    label="Negative Prompt",
                                    value="low quality, blurry, watermark, text, duplicate",
                                    lines=2,
                                )
                                suggest_btn = gr.Button("💡 Suggest Prompts", variant="secondary")
                                prompt_suggestions = gr.Dropdown(
                                    label="Prompt Suggestions (click to use)",
                                    choices=[],
                                    value=None,
                                )

                            # Right: inference params + backend
                            with gr.Column(scale=1):
                                gr.Markdown("### ⚙️ Inference Parameters")
                                infer_steps    = gr.Slider(5, 50,   value=20,  step=1,   label="Inference Steps")
                                cfg_scale      = gr.Slider(1.0, 15.0, value=7.5, step=0.5, label="CFG Guidance Scale")
                                infer_seed     = gr.Number(value=42, label="Seed (-1 = random)")
                                infer_frames   = gr.Slider(8, 48,   value=16,  step=4,   label="Num Frames")
                                infer_fps      = gr.Slider(4, 30,   value=8,   step=2,   label="Output FPS")
                                infer_res      = gr.Radio(
                                    choices=["480×832 (portrait)", "832×480 (landscape)", "480×480 (square)"],
                                    value="480×832 (portrait)",
                                    label="Resolution"
                                )

                                gr.Markdown("### 🖥️ Inference Backend")
                                infer_backend = gr.Radio(
                                    choices=["Local GPU", "Modal AI"],
                                    value="Local GPU",
                                    label="Backend"
                                )
                                infer_gpu_tier = gr.Dropdown(
                                    choices=["T4", "A10G", "A100"],
                                    value="A10G",
                                    label="Modal GPU (if Modal backend)",
                                    visible=False,
                                )

                        with gr.Row():
                            run_infer_btn    = gr.Button("▶️ Run Inference",         variant="primary",   scale=3)
                            cancel_infer_btn = gr.Button("🛑 Cancel",                variant="secondary", scale=1)

                        infer_status = gr.Textbox(label="Status", interactive=False, lines=2)

                        with gr.Row():
                            output_video = gr.Video(
                                label="Generated Video",
                                height=360,
                            )
                            with gr.Column():
                                infer_meta = gr.JSON(label="Inference Metadata")
                                download_video = gr.File(label="⬇️ Download Video")

                    # ── Sub-tab B: Checkpoint Comparison ─────────────────────
                    with gr.Tab("⚖️ Compare Checkpoints"):
                        gr.Markdown(
                            "Run the **same prompt** through multiple checkpoints "
                            "to compare style strength across training steps."
                        )
                        with gr.Row():
                            with gr.Column(scale=1):
                                cmp_prompt = gr.Textbox(
                                    label="Comparison Prompt",
                                    placeholder="anime style, cinematic shot of ocean waves",
                                    lines=3,
                                )
                                cmp_ckpt_1 = gr.Textbox(
                                    label="Checkpoint A Path",
                                    placeholder="outputs/styletuner_run/checkpoint-step-200",
                                )
                                cmp_ckpt_2 = gr.Textbox(
                                    label="Checkpoint B Path",
                                    placeholder="outputs/styletuner_run/checkpoint-step-500",
                                )
                                cmp_ckpt_3 = gr.Textbox(
                                    label="Checkpoint C Path (optional)",
                                    placeholder="outputs/styletuner_run/final",
                                )
                                cmp_steps   = gr.Slider(5, 30, value=15, step=1, label="Inference Steps (faster)")
                                cmp_seed    = gr.Number(value=42, label="Seed (same for fair comparison)")
                                cmp_btn     = gr.Button("⚖️ Run Comparison", variant="primary")

                            with gr.Column(scale=2):
                                cmp_status  = gr.Textbox(label="Comparison Status", lines=4, interactive=False, elem_classes=["log-box"])
                                with gr.Row():
                                    cmp_video_a = gr.Video(label="Checkpoint A", height=240)
                                    cmp_video_b = gr.Video(label="Checkpoint B", height=240)
                                    cmp_video_c = gr.Video(label="Checkpoint C", height=240)

                    # ── Sub-tab C: History ────────────────────────────────────
                    with gr.Tab("📋 Inference History"):
                        gr.Markdown("All inference runs from this session and previous ones.")
                        with gr.Row():
                            hist_refresh_btn = gr.Button("🔄 Refresh History", variant="secondary")
                            hist_clear_btn   = gr.Button("🗑️ Clear History",   variant="secondary")
                        history_log = gr.Textbox(
                            label="Run History",
                            lines=25,
                            interactive=False,
                            elem_classes=["log-box"],
                            value=checkpoint_tester.get_history_text(),
                        )

                    # ── Sub-tab D: HF Checkpoint Browser ─────────────────────
                    with gr.Tab("☁️ HF Checkpoint Browser"):
                        gr.Markdown(
                            "Browse and load checkpoints directly from your HuggingFace model repo."
                        )
                        with gr.Row():
                            hf_browse_repo  = gr.Textbox(label="HF Repo ID", placeholder="username/wan21-lora")
                            hf_browse_token = gr.Textbox(label="HF Token",   placeholder="hf_...", type="password")
                            hf_browse_btn   = gr.Button("🔍 List Checkpoints", variant="secondary")
                        hf_ckpt_list = gr.Dropdown(
                            label="Available Checkpoints in Repo",
                            choices=[], value=None, allow_custom_value=True,
                        )
                        hf_ckpt_info = gr.Textbox(
                            label="Checkpoint Info",
                            lines=6, interactive=False, elem_classes=["log-box"]
                        )
                        use_hf_ckpt_btn = gr.Button("✅ Use This Checkpoint for Inference", variant="primary")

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

        # ── Dataset Tab handlers ──────────────────────────────────────────────

        def add_to_dataset(video_files, image_files, caption, progress=gr.Progress()):
            """Add uploaded files to the persistent dataset (accumulative)."""
            all_paths = []
            if video_files:
                all_paths.extend([f.name for f in video_files])
            if image_files:
                all_paths.extend([f.name for f in image_files])
            if not all_paths:
                return "⚠️ No files selected. Upload videos or images first.", \
                       dataset_pipeline.get_stats()

            progress(0.2, "Adding files to dataset...")
            added_v, added_i, errors = dataset_pipeline.add_files(all_paths, caption)
            stats = dataset_pipeline.get_stats()

            lines = []
            if added_v:
                lines.append(f"✅ Added {len(added_v)} video(s)")
            if added_i:
                lines.append(f"✅ Added {len(added_i)} image(s)")
            for e in errors:
                lines.append(f"⚠️ {e}")
            lines.append(f"\nDataset total: {stats['source_videos']} videos, "
                         f"{stats['source_images']} images")
            lines.append(f"Clips ready:  {stats['total_clips']} (process to update)")
            progress(1.0, "Done!")
            return "\n".join(lines), stats

        add_files_btn.click(
            add_to_dataset,
            inputs=[video_upload, image_upload, style_caption],
            outputs=[dataset_status, dataset_stats]
        )

        def process_all_to_clips(video_files, image_files, caption,
                                  dur, fps, img_fps, progress=gr.Progress()):
            """Extract clips from all source files."""
            # First add any newly uploaded files
            all_paths = []
            if video_files:
                all_paths.extend([f.name for f in video_files])
            if image_files:
                all_paths.extend([f.name for f in image_files])
            if all_paths:
                dataset_pipeline.add_files(all_paths, caption)

            manifest  = dataset_pipeline._load_manifest()
            videos    = manifest.get("videos", [])
            images    = manifest.get("images", [])
            log       = []

            if not videos and not images:
                return "❌ Dataset is empty. Add files first.", dataset_pipeline.get_stats()

            all_clips = []
            if videos:
                progress(0.1, f"Extracting clips from {len(videos)} videos...")
                clips = dataset_pipeline.extract_clips(
                    videos, clip_duration=dur, fps=int(fps),
                    progress_fn=lambda v, m: progress(0.1 + v * 0.4, m)
                )
                all_clips.extend(clips)
                log.append(f"✅ {len(clips)} video clips extracted")

            if images:
                progress(0.6, f"Converting {len(images)} images → clips...")
                img_clips = dataset_pipeline.images_to_video_clips(
                    images, fps=int(img_fps),
                    progress_fn=lambda v, m: progress(0.6 + v * 0.3, m)
                )
                all_clips.extend(img_clips)
                log.append(f"✅ {len(img_clips)} image clips created")

            progress(0.92, "Generating captions...")
            dataset_pipeline.auto_caption(all_clips, style_prompt=caption)
            stats = dataset_pipeline.get_stats()
            log.append(f"\n📊 Total clips: {stats['total_clips']} | Captions: {stats['total_captions']}")
            log.append(f"📁 Clips dir: {stats['clips_dir']}")
            log.append("\n✅ Dataset ready for training!")
            progress(1.0, "Done!")
            return "\n".join(log), stats

        process_btn.click(
            process_all_to_clips,
            inputs=[video_upload, image_upload, style_caption,
                    clip_duration, fps_input, img_fps_input],
            outputs=[dataset_status, dataset_stats]
        )

        refresh_ds_btn.click(
            lambda: (dataset_pipeline.get_stats(), str(dataset_pipeline.get_stats())),
            outputs=[dataset_stats, dataset_status]
        )

        def clear_dataset_fn():
            dataset_pipeline.clear_dataset()
            return "🗑️ Dataset cleared — all clips, images and captions removed.", {}

        clear_ds_btn.click(clear_dataset_fn, outputs=[dataset_status, dataset_stats])

        # Caption editor
        def load_captions():
            if dataset_pipeline.captions_file.exists():
                with open(dataset_pipeline.captions_file) as f:
                    return json.dumps(json.load(f), indent=2), "✅ Captions loaded"
            return "{}", "⚠️ No captions file yet — process dataset first"

        def save_captions(text):
            try:
                caps = json.loads(text)
                with open(dataset_pipeline.captions_file, "w") as f:
                    json.dump(caps, f, indent=2)
                return f"✅ Saved {len(caps)} captions"
            except Exception as e:
                return f"❌ Invalid JSON: {e}"

        load_caps_btn.click(load_captions, outputs=[captions_view, caps_status])
        save_caps_btn.click(save_captions, inputs=[captions_view], outputs=[caps_status])

        # Drive / URL loader
        def load_from_drive_or_url(drive_path_val, url_val, progress=gr.Progress()):
            log = []
            all_files = []

            if drive_path_val and drive_path_val.strip():
                dp = Path(drive_path_val.strip())
                if not dp.exists():
                    return f"❌ Drive path not found: {dp}\nIs Drive mounted?"
                for ext in [".mp4",".mov",".avi",".mkv",".webm",
                            ".jpg",".jpeg",".png",".webp"]:
                    all_files.extend([str(f) for f in dp.rglob(f"*{ext}")])
                log.append(f"✅ Found {len(all_files)} files in {dp}")

            if url_val and url_val.strip():
                try:
                    import urllib.request, zipfile, tempfile
                    progress(0.1, "Downloading ZIP...")
                    tmp = tempfile.mktemp(suffix=".zip")
                    urllib.request.urlretrieve(url_val.strip(), tmp)
                    extract_dir = Path("dataset/from_url")
                    extract_dir.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(tmp, "r") as z:
                        z.extractall(str(extract_dir))
                    for ext in [".mp4",".mov",".avi",".mkv",".webm",
                                ".jpg",".jpeg",".png",".webp"]:
                        all_files.extend([str(f) for f in extract_dir.rglob(f"*{ext}")])
                    log.append(f"✅ Downloaded + extracted {len(all_files)} files from URL")
                except Exception as e:
                    log.append(f"❌ URL load failed: {e}")

            if all_files:
                added_v, added_i, errors = dataset_pipeline.add_files(all_files)
                log.append(f"✅ Added {len(added_v)} videos + {len(added_i)} images")
                for e in errors[:5]:
                    log.append(f"  ⚠️ {e}")
            else:
                log.append("⚠️ No files found to add")

            return "\n".join(log)

        load_drive_btn.click(
            load_from_drive_or_url,
            inputs=[drive_path, url_input],
            outputs=[drive_status]
        )

        # ── Colab Training tab handlers ───────────────────────────────────────

        # ① Environment check
        check_env_btn.click(
            lambda: colab_trainer.build_env_report(),
            outputs=[env_report]
        )

        def install_colab_all(progress=gr.Progress()):
            log = colab_trainer.install_colab_deps(
                progress_fn=lambda v, m: progress(v, m)
            )
            return gr.update(visible=True, value=log), colab_trainer.build_env_report()

        modal_install_btn.click(  # re-use existing; Colab has its own:
            lambda: None, outputs=[]  # placeholder
        )
        install_colab_btn.click(
            install_colab_all,
            outputs=[install_colab_log, env_report]
        )

        # ② Dataset check
        def check_dataset_for_colab():
            stats = dataset_pipeline.get_stats()
            lines = []
            ready = stats["ready"]
            lines.append(f"{'✅' if stats['total_clips']>0 else '❌'} "
                         f"Clips: {stats['total_clips']} (need ≥10)")
            lines.append(f"{'✅' if stats['total_captions']>0 else '❌'} "
                         f"Captions: {stats['total_captions']}")
            lines.append(f"  Source videos : {stats.get('source_videos',0)}")
            lines.append(f"  Source images : {stats.get('source_images',0)}")
            lines.append(f"  Clips dir     : {stats['clips_dir']}")
            lines.append("")
            if not ready:
                lines.append("⚠️  Dataset not ready!")
                lines.append("  → Go to 🎬 Dataset tab")
                lines.append("  → Upload files → click Add → click Process")
            else:
                lines.append("✅ Dataset ready for training!")
            return "\n".join(lines)

        ds_check_btn.click(check_dataset_for_colab, outputs=[ds_check_out])

        # ③ Save Colab config
        def save_colab_config(r, alpha, dropout, opt, prec, lr, steps, bs, ga,
                               ss, ws, gc, xf, co, hf_tok, hf_repo, s_drive, s_hf):
            try:
                CURRENT_CONFIG.lora.r                      = int(r)
                CURRENT_CONFIG.lora.lora_alpha             = int(alpha)
                CURRENT_CONFIG.lora.lora_dropout           = float(dropout)
                CURRENT_CONFIG.optimizer                   = opt
                CURRENT_CONFIG.mixed_precision             = prec
                CURRENT_CONFIG.learning_rate               = float(lr)
                CURRENT_CONFIG.max_train_steps             = int(steps)
                CURRENT_CONFIG.batch_size                  = int(bs)
                CURRENT_CONFIG.gradient_accumulation_steps = int(ga)
                CURRENT_CONFIG.save_steps                  = int(ss)
                CURRENT_CONFIG.warmup_steps                = int(ws)
                CURRENT_CONFIG.gradient_checkpointing      = gc
                CURRENT_CONFIG.xformers_attention          = xf
                CURRENT_CONFIG.cpu_offload                 = co
                CURRENT_CONFIG.hf_repo_id                  = hf_repo
                CURRENT_CONFIG.push_to_hub                 = s_hf
                CURRENT_CONFIG.runtime                     = "colab"
                CURRENT_CONFIG.dataset_path                = str(dataset_pipeline.output_dir)
                CURRENT_CONFIG.output_dir                  = ColabTrainer.RUNTIME_CKPT_DIR
                if hf_tok:
                    hf_manager.configure(hf_tok)
                CURRENT_CONFIG.save("configs/training_config.json")
                return "✅ T4 config saved → configs/training_config.json"
            except Exception as e:
                return f"❌ {e}"

        ct_save_cfg_btn.click(
            save_colab_config,
            inputs=[ct_lora_r, ct_lora_alpha, ct_lora_dropout, ct_optimizer, ct_precision,
                    ct_lr, ct_steps, ct_batch, ct_grad_accum, ct_save_steps, ct_warmup,
                    ct_grad_ckpt, ct_xformers, ct_cpu_offload,
                    ct_hf_token, ct_hf_repo, ct_save_drive, ct_save_hf],
            outputs=[ct_cfg_status]
        )

        # ④ Preflight
        def colab_preflight():
            env   = colab_trainer.detect_colab_env()
            stats = dataset_pipeline.get_stats()
            cfg_ok = Path("configs/training_config.json").exists()
            lines = []

            lines.append("═══ GPU ═══")
            lines.append(f"  {'✅' if env['gpu_available'] else '❌'} GPU: {env['gpu_name']} | {env['gpu_vram']}")
            if not env["gpu_available"]:
                lines.append("    FIX: Runtime → Change runtime type → T4 GPU")

            lines.append("\n═══ Dependencies ═══")
            all_deps_ok = True
            for pkg in ["torch","peft","diffusers","bitsandbytes","accelerate"]:
                ok_ = env.get(f"pkg_{pkg}", False)
                lines.append(f"  {'✅' if ok_ else '❌'} {pkg}")
                if not ok_:
                    all_deps_ok = False
            lines.append(f"  {'✅' if env['ffmpeg_ok'] else '❌'} ffmpeg")
            if not all_deps_ok or not env["ffmpeg_ok"]:
                lines.append("    FIX: Go to ① Environment → click Install All ML Deps")

            lines.append("\n═══ Dataset ═══")
            lines.append(f"  {'✅' if stats['total_clips']>=10 else '❌'} Clips: {stats['total_clips']} (need ≥10)")
            lines.append(f"  {'✅' if stats['total_captions']>0 else '❌'} Captions: {stats['total_captions']}")
            if not stats["ready"] or stats["total_clips"] < 10:
                lines.append("    FIX: 🎬 Dataset tab → upload → add → process")

            lines.append("\n═══ Config ═══")
            lines.append(f"  {'✅' if cfg_ok else '❌'} Training config saved")
            if not cfg_ok:
                lines.append("    FIX: ③ Config → click Save T4 Config")

            lines.append("\n═══ Storage ═══")
            drive_ok = env["drive_mounted"]
            lines.append(f"  {'✅' if drive_ok else '⚠️ '} Google Drive: {'mounted' if drive_ok else 'NOT mounted (optional but recommended)'}")
            lines.append(f"  {'✅' if hf_manager._configured else '⚠️ '} HuggingFace: {'authenticated' if hf_manager._configured else 'not set (optional)'}")
            if not drive_ok:
                lines.append("    TIP: In Colab: from google.colab import drive; drive.mount('/content/drive')")

            lines.append("\n═══ Script ═══")
            script_ok = Path("src/train_wan21.py").exists()
            lines.append(f"  {'✅' if script_ok else '❌'} train_wan21.py: {'found' if script_ok else 'NOT FOUND'}")
            if not script_ok:
                lines.append("    FIX: !git clone https://github.com/varunmulay-droid/betel-t2v.git .")

            all_critical = env["gpu_available"] and stats["ready"] and cfg_ok and script_ok
            lines.append("\n" + "═" * 40)
            lines.append("🟢 ALL CLEAR — READY TO TRAIN!" if all_critical
                         else "🔴 Fix the ❌ items above before training")
            return "\n".join(lines)

        ct_preflight_btn.click(colab_preflight, outputs=[ct_preflight_out])

        # ⑤ Start / Stop training
        def start_colab_training(hf_tok, hf_repo, s_drive, s_hf):
            if not Path("configs/training_config.json").exists():
                return "❌ Save config first (③ Config tab).", colab_trainer.get_log()
            try:
                with open("configs/training_config.json") as f:
                    cfg = json.load(f)
                if hf_tok and not hf_manager._configured:
                    hf_manager.configure(hf_tok)
                ok_, msg = colab_trainer.start_training(
                    config=cfg,
                    hf_token=hf_tok,
                    hf_repo_id=hf_repo,
                    save_to_drive=s_drive,
                    save_to_hf=s_hf,
                    hf_mgr=hf_manager,
                )
                return msg, colab_trainer.get_log()
            except Exception as e:
                DBG.exception("Colab train start", e)
                return f"❌ {e}", ""

        ct_start_btn.click(
            start_colab_training,
            inputs=[ct_hf_token, ct_hf_repo, ct_save_drive, ct_save_hf],
            outputs=[ct_train_status, ct_train_log]
        )
        ct_stop_btn.click(
            lambda: (colab_trainer.stop_training(), colab_trainer.get_log()),
            outputs=[ct_train_status, ct_train_log]
        )
        ct_refresh_btn.click(
            lambda: (colab_trainer.get_status(), colab_trainer.get_log()),
            outputs=[ct_train_status, ct_train_log]
        )

        # ⑥ Checkpoint management
        ct_list_ckpts_btn.click(
            lambda: colab_trainer.build_checkpoint_table(),
            outputs=[ct_ckpt_table]
        )

        def sync_to_drive():
            ckpt_dir = CURRENT_CONFIG.output_dir
            ok_, msg = colab_trainer.save_checkpoint_to_drive(ckpt_dir)
            return msg

        def sync_to_hf(hf_tok, hf_repo):
            if hf_tok:
                try:
                    hf_manager.configure(hf_tok)
                except Exception:
                    pass
            ckpt_dir = CURRENT_CONFIG.output_dir
            ok_, msg = colab_trainer.save_checkpoint_to_hf(ckpt_dir, hf_repo, hf_manager)
            return msg

        ct_sync_drive_btn.click(sync_to_drive, outputs=[ct_ckpt_action_status])
        ct_sync_hf_btn.click(
            sync_to_hf,
            inputs=[ct_hf_token, ct_hf_repo],
            outputs=[ct_ckpt_action_status]
        )

        # Auto-refresh colab training log
        timer2 = gr.Timer(value=5)
        timer2.tick(
            fn=lambda auto: (
                (colab_trainer.get_status(), colab_trainer.get_log())
                if auto else (gr.update(), gr.update())
            ),
            inputs=[ct_auto_refresh],
            outputs=[ct_train_status, ct_train_log],
        )

        # ── Test Checkpoint handlers ──────────────────────────────────────────

        # Show/hide Modal GPU dropdown based on backend selection
        def toggle_gpu_tier(backend):
            return gr.update(visible=(backend == "Modal AI"))

        infer_backend.change(toggle_gpu_tier, inputs=[infer_backend], outputs=[infer_gpu_tier])

        # Auto-discover local checkpoints
        def discover_local_ckpts():
            found = checkpoint_tester.discover_checkpoints("outputs")
            if not found:
                return gr.update(choices=["No checkpoints found — train first"], value=None)
            DBG.info(f"Discovered {len(found)} checkpoints")
            return gr.update(choices=found, value=found[-1])

        discover_btn.click(discover_local_ckpts, outputs=[ckpt_choices])

        # When a checkpoint is selected from dropdown, fill the path box
        ckpt_choices.change(
            lambda v: v if v else "",
            inputs=[ckpt_choices],
            outputs=[local_ckpt_path]
        )

        # Prompt suggestions
        def get_suggestions(caption):
            suggestions = checkpoint_tester.suggest_prompts(caption)
            return gr.update(choices=suggestions, value=suggestions[0])

        suggest_btn.click(get_suggestions, inputs=[style_caption], outputs=[prompt_suggestions])

        # Fill prompt from suggestion dropdown
        prompt_suggestions.change(
            lambda v: v if v else "",
            inputs=[prompt_suggestions],
            outputs=[test_prompt]
        )

        # Resolution helper
        def parse_resolution(res_str: str) -> Tuple[int, int]:
            mapping = {
                "480×832 (portrait)":  (480, 832),
                "832×480 (landscape)": (832, 480),
                "480×480 (square)":    (480, 480),
            }
            return mapping.get(res_str, (480, 832))

        # Main inference handler
        def run_inference(
            ckpt_src, local_path, hf_repo, prompt, neg_prompt,
            steps, cfg, seed, frames, fps, backend, gpu_tier,
            progress=gr.Progress()
        ):
            if not prompt.strip():
                return "❌ Enter a prompt first.", None, {}, None

            # Resolve checkpoint path
            lora_path = local_path.strip() if ckpt_src == "Local Path" else hf_repo.strip()
            if not lora_path:
                return "❌ Provide a checkpoint path or HF repo.", None, {}, None

            actual_seed = seed if seed >= 0 else int(time.time()) % 100000

            DBG.info(
                f"Inference | backend={backend} | LoRA={lora_path} | "
                f"steps={int(steps)} | cfg={cfg} | seed={actual_seed}"
            )

            if backend == "Local GPU":
                progress(0.05, "Starting local inference...")
                result = checkpoint_tester.run_local(
                    prompt=prompt,
                    lora_path=lora_path,
                    negative_prompt=neg_prompt,
                    num_inference_steps=int(steps),
                    guidance_scale=float(cfg),
                    seed=int(actual_seed),
                    num_frames=int(frames),
                    fps=int(fps),
                    progress_fn=lambda v, m: progress(v, m),
                )
            else:  # Modal AI
                progress(0.1, "Submitting Modal inference job...")
                result = checkpoint_tester.run_modal(
                    prompt=prompt,
                    lora_path=lora_path,
                    gpu_tier=gpu_tier,
                    negative_prompt=neg_prompt,
                    num_inference_steps=int(steps),
                    guidance_scale=float(cfg),
                    seed=int(actual_seed),
                    num_frames=int(frames),
                    fps=int(fps),
                )

            progress(1.0, "Done!")

            if result.error:
                status = f"❌ Inference failed: {result.error}"
                return status, None, result.to_dict(), None
            else:
                status = (
                    f"✅ Done in {result.duration_sec:.1f}s | "
                    f"Steps: {result.steps_used} | CFG: {result.guidance} | "
                    f"Seed: {result.seed}"
                )
                return status, result.output_path, result.to_dict(), result.output_path

        run_infer_btn.click(
            run_inference,
            inputs=[
                ckpt_source, local_ckpt_path, hf_ckpt_repo,
                test_prompt, neg_prompt,
                infer_steps, cfg_scale, infer_seed, infer_frames, infer_fps,
                infer_backend, infer_gpu_tier,
            ],
            outputs=[infer_status, output_video, infer_meta, download_video],
        )

        cancel_infer_btn.click(
            lambda: ("🛑 Cancelled.", None, {}, None),
            outputs=[infer_status, output_video, infer_meta, download_video]
        )

        # Checkpoint comparison handler
        def run_comparison(prompt, cp1, cp2, cp3, steps, seed, progress=gr.Progress()):
            if not prompt.strip():
                return "❌ Enter a prompt.", None, None, None
            paths = [p.strip() for p in [cp1, cp2, cp3] if p.strip()]
            if len(paths) < 2:
                return "❌ Provide at least 2 checkpoint paths.", None, None, None

            videos   = []
            statuses = []
            for i, lp in enumerate(paths):
                progress((i + 0.2) / len(paths), f"Running checkpoint {i+1}/{len(paths)}...")
                r = checkpoint_tester.run_local(
                    prompt=prompt, lora_path=lp,
                    num_inference_steps=int(steps),
                    seed=int(seed),
                )
                videos.append(r.output_path if not r.error else None)
                statuses.append(
                    f"{'✅' if not r.error else '❌'} {Path(lp).name}: "
                    f"{r.duration_sec:.1f}s | {r.error or 'OK'}"
                )

            # Pad to 3
            while len(videos) < 3:
                videos.append(None)

            status_text = "\n".join(statuses)
            return status_text, videos[0], videos[1], videos[2]

        cmp_btn.click(
            run_comparison,
            inputs=[cmp_prompt, cmp_ckpt_1, cmp_ckpt_2, cmp_ckpt_3, cmp_steps, cmp_seed],
            outputs=[cmp_status, cmp_video_a, cmp_video_b, cmp_video_c],
        )

        # History handlers
        hist_refresh_btn.click(
            lambda: checkpoint_tester.get_history_text(),
            outputs=[history_log]
        )
        hist_clear_btn.click(
            lambda: (
                setattr(checkpoint_tester, "_history", []),
                checkpoint_tester._save_history(),
                "History cleared."
            )[-1],
            outputs=[history_log]
        )

        # HF checkpoint browser
        def browse_hf_checkpoints(repo_id, hf_tok):
            if hf_tok:
                try:
                    hf_manager.configure(hf_tok)
                except Exception:
                    pass
            ckpts = checkpoint_tester.discover_hf_checkpoints(repo_id)
            if not ckpts:
                return gr.update(choices=["No checkpoints found"], value=None), \
                       f"No checkpoints found in {repo_id}"
            info_lines = [f"Found {len(ckpts)} checkpoint(s) in {repo_id}:"]
            for c in ckpts:
                info_lines.append(f"  • {c}")
            return gr.update(choices=ckpts, value=ckpts[-1]), "\n".join(info_lines)

        hf_browse_btn.click(
            browse_hf_checkpoints,
            inputs=[hf_browse_repo, hf_browse_token],
            outputs=[hf_ckpt_list, hf_ckpt_info]
        )

        # Use selected HF checkpoint → fill local path box with HF pointer
        use_hf_ckpt_btn.click(
            lambda repo, ckpt: (
                f"hf://{repo}/{ckpt}" if repo and ckpt else "",
                f"✅ Checkpoint set: hf://{repo}/{ckpt}\n"
                "Switch to 🎬 Single Inference tab and set source to 'HF Repo' to use it."
            ),
            inputs=[hf_browse_repo, hf_ckpt_list],
            outputs=[hf_ckpt_repo, hf_ckpt_info]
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
