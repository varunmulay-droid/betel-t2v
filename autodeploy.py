"""
autodeploy.py
=============
WAN 2.1 StyleTuner — One-shot deploy from Colab to HuggingFace Space
Space  : https://huggingface.co/spaces/varunm2004/betel-t2v
GitHub : https://github.com/varunmulay-droid/betel-t2v

Run in Colab (CPU runtime is fine):
    !python autodeploy.py

Or with a custom HF token:
    !HF_TOKEN=hf_xxx python autodeploy.py
"""

import os, sys, time, shutil, subprocess, requests
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

HF_TOKEN    = os.environ.get("HF_TOKEN", "")   # set via: export HF_TOKEN=hf_...
GH_TOKEN    = os.environ.get("GH_TOKEN", "")   # set via: export GH_TOKEN=ghp_...
SPACE_ID    = "varunm2004/betel-t2v"
GITHUB_REPO = "https://github.com/varunmulay-droid/betel-t2v.git"
CLONE_DIR   = "/tmp/betel-t2v-deploy"

# Files to exclude from the HF Space upload
IGNORE = [
    "*.pyc", "__pycache__", "*.egg-info",
    ".git", ".gitignore",
    "models/", "dataset/clips/", "outputs/",
    ".venv/", "venv/", "*.log", "logs/",
    "docker/",           # we write a clean Dockerfile to root
    "docker-compose.yml",
    ".github/", "notebooks/", "tests/",
    "generated/", "cache/",
]

# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile — fast, HF Spaces-compatible (python:3.11-slim, no broken ARGs)
# ─────────────────────────────────────────────────────────────────────────────

DOCKERFILE = """\
# WAN 2.1 StyleTuner — HuggingFace Spaces
# Base: python:3.11-slim  (fast ~3 min build, no CUDA needed for the UI layer)
# GPU training is dispatched to Modal AI / Colab — not run inside this image.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \\
        git ffmpeg libgl1 libglib2.0-0 curl \\
    && apt-get clean && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 appuser

WORKDIR /app

COPY requirements_ui.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \\
    pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY src/ ./src/
COPY configs/ ./configs/

RUN mkdir -p dataset/clips models outputs logs generated cache && \\
    chown -R appuser:appuser /app

USER appuser

ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860
ENV PYTHONUNBUFFERED=1

EXPOSE 7860
CMD ["python", "app.py"]
"""

# UI-only requirements (fast Docker build — no heavy ML)
REQUIREMENTS_UI = """\
# WAN 2.1 StyleTuner — UI requirements
# Heavy ML packages install at training time inside Modal / Colab
gradio>=4.40.0
huggingface_hub>=0.22.0
requests
tqdm
pyyaml
psutil
"""

# HF Spaces README front-matter (only valid colors)
README_FM = """\
---
title: WAN 2.1 T2V StyleTuner
emoji: ⚡
colorFrom: purple
colorTo: blue
sdk: docker
app_port: 7860
pinned: true
license: apache-2.0
tags:
  - video-generation
  - fine-tuning
  - lora
  - text-to-video
  - modal-ai
---
"""

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

G = "\033[92m"; Y = "\033[93m"; R = "\033[91m"; C = "\033[96m"; B = "\033[1m"; E = "\033[0m"

def ok(m):   print(f"{G}  ✅ {m}{E}")
def warn(m): print(f"{Y}  ⚠️  {m}{E}")
def err(m):  print(f"{R}  ❌ {m}{E}")
def info(m): print(f"{C}  ℹ️  {m}{E}")
def step(n, t): print(f"\n{B}{'─'*56}\n  STEP {n}: {t}\n{'─'*56}{E}")

def run(cmd, cwd=None):
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
    if r.returncode != 0:
        err(f"Command failed: {' '.join(cmd)}")
        print(r.stderr[:500])
        raise SystemExit(1)
    return r


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Install huggingface_hub + validate tokens
# ─────────────────────────────────────────────────────────────────────────────

def step1_validate():
    step(1, "Install huggingface_hub & Validate Tokens")

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "huggingface_hub>=0.22", "requests"],
        check=True
    )

    from huggingface_hub import HfApi, login

    # HF
    print(f"  HF token  : {HF_TOKEN[:12]}...")
    try:
        login(token=HF_TOKEN, add_to_git_credential=True)
        api  = HfApi(token=HF_TOKEN)
        user = api.whoami()
        ok(f"HF authenticated as @{user['name']}")
    except Exception as e:
        err(f"HF token invalid: {e}")
        raise SystemExit("Fix HF_TOKEN at the top of this script.")

    # GitHub
    print(f"  GH token  : {GH_TOKEN[:12]}...")
    try:
        r = requests.get(
            "https://api.github.com/user",
            headers={"Authorization": f"token {GH_TOKEN}"},
            timeout=10,
        )
        if r.status_code == 200:
            ok(f"GitHub authenticated as @{r.json()['login']}")
        else:
            warn(f"GitHub returned {r.status_code} (proceeding anyway)")
    except Exception as e:
        warn(f"GitHub check skipped: {e}")

    return HfApi(token=HF_TOKEN)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Clone latest code from GitHub
# ─────────────────────────────────────────────────────────────────────────────

def step2_clone():
    step(2, "Clone Latest Code from GitHub")

    clone = Path(CLONE_DIR)
    if clone.exists():
        info(f"Removing old clone...")
        shutil.rmtree(clone)

    auth_url = GITHUB_REPO.replace("https://", f"https://{GH_TOKEN}@")
    info(f"Cloning {GITHUB_REPO} ...")
    run(["git", "clone", "--depth=1", auth_url, CLONE_DIR])

    # Show what we got
    commit = subprocess.run(
        ["git", "log", "--oneline", "-1"],
        capture_output=True, text=True, cwd=CLONE_DIR
    ).stdout.strip()
    ok(f"Cloned @ {commit}")

    for f in sorted(clone.iterdir()):
        print(f"     {'📁' if f.is_dir() else '📄'} {f.name}")

    return clone


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Patch files for HF Spaces
# ─────────────────────────────────────────────────────────────────────────────

def step3_patch(repo: Path):
    step(3, "Patch Files for HF Spaces")

    # 1. Write clean Dockerfile to root
    (repo / "Dockerfile").write_text(DOCKERFILE)
    ok("Dockerfile written (python:3.11-slim, no broken ARGs)")

    # 2. Write lightweight UI requirements
    (repo / "requirements_ui.txt").write_text(REQUIREMENTS_UI)
    ok("requirements_ui.txt written (UI-only, fast build)")

    # 3. Patch README front-matter
    readme = repo / "README.md"
    body   = ""
    if readme.exists():
        raw = readme.read_text()
        if raw.startswith("---"):
            parts = raw.split("---", 2)
            body  = parts[2].lstrip("\n") if len(parts) >= 3 else raw
        else:
            body = raw
    readme.write_text(README_FM + body)
    ok("README.md front-matter patched (colorTo: blue)")

    # 4. Verify critical files
    for f in ["app.py", "requirements_ui.txt", "Dockerfile"]:
        if (repo / f).exists():
            ok(f"{f} ✓")
        else:
            err(f"{f} MISSING — check your GitHub repo")
            raise SystemExit(1)

    # Show Dockerfile preview
    print(f"\n{C}  ── Dockerfile (first 8 lines) ──────────────────{E}")
    for line in DOCKERFILE.strip().split("\n")[:8]:
        print(f"    {line}")
    print(f"{C}  ─────────────────────────────────────────────────{E}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Upload to HF Space
# ─────────────────────────────────────────────────────────────────────────────

def step4_upload(api, repo: Path):
    step(4, f"Upload to HF Space: {SPACE_ID}")

    info(f"Checking space {SPACE_ID} ...")
    try:
        si = api.space_info(SPACE_ID)
        ok(f"Space found: {si.id}")
    except Exception:
        warn("Space not found — creating it")
        api.create_repo(
            repo_id=SPACE_ID, repo_type="space",
            space_sdk="docker", private=False, exist_ok=True,
        )
        ok(f"Space created: {SPACE_ID}")
        time.sleep(3)

    info("Uploading (1–3 min)...")
    url = api.upload_folder(
        folder_path=str(repo),
        repo_id=SPACE_ID,
        repo_type="space",
        ignore_patterns=IGNORE,
        commit_message=(
            f"🚀 Auto-deploy WAN 2.1 StyleTuner "
            f"@ {time.strftime('%Y-%m-%d %H:%M')} | "
            f"Modal AI integration"
        ),
        run_as_future=False,
    )
    ok(f"Upload complete → {url}")
    return url


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Add secrets to the Space
# ─────────────────────────────────────────────────────────────────────────────

def step5_secrets():
    step(5, "Add Secrets to HF Space")

    for key, value in {
        "HF_TOKEN": HF_TOKEN,
        "GH_TOKEN": GH_TOKEN,
    }.items():
        if not value:
            warn(f"{key} empty, skipped")
            continue
        try:
            r = requests.post(
                f"https://huggingface.co/api/spaces/{SPACE_ID}/secrets",
                headers={"Authorization": f"Bearer {HF_TOKEN}"},
                json={"key": key, "value": value},
                timeout=15,
            )
            if r.status_code in (200, 201):
                ok(f"{key} injected as Space secret")
            else:
                warn(f"{key}: HTTP {r.status_code} — add manually in Space settings")
        except Exception as e:
            warn(f"{key} failed: {e}")

    info(f"Manage secrets → https://huggingface.co/spaces/{SPACE_ID}/settings")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Poll build status
# ─────────────────────────────────────────────────────────────────────────────

def step6_wait():
    step(6, "Waiting for Docker Build (~3–5 min)")

    build_url = f"https://huggingface.co/spaces/{SPACE_ID}?logs=build"
    info(f"Build logs → {build_url}")

    ICONS = {
        "BUILDING":    "🔨", "RUNNING":     "🟢",
        "STOPPED":     "🔴", "ERROR":       "❌",
        "SLEEPING":    "😴", "APP_STARTING":"⏳",
        "PAUSED":      "⏸",  "UNKNOWN":     "❓",
    }
    prev  = None
    start = time.time()

    for _ in range(600 // 15):           # 10 min max
        try:
            r = requests.get(
                f"https://huggingface.co/api/spaces/{SPACE_ID}",
                headers={"Authorization": f"Bearer {HF_TOKEN}"},
                timeout=10,
            )
            status = (r.json().get("runtime", {}).get("stage", "UNKNOWN")
                      if r.ok else "UNKNOWN")
        except Exception:
            status = "UNKNOWN"

        elapsed = int(time.time() - start)
        icon    = ICONS.get(status, "❓")

        if status != prev:
            print(f"  [{elapsed:>3}s] {icon} → {status}")
            prev = status

        if status == "RUNNING":
            print()
            ok("Build complete — Space is LIVE!")
            return True

        if status == "ERROR":
            err(f"Build failed → {build_url}")
            return False

        time.sleep(15)

    warn("Timed out after 10 min — check Space manually")
    return False


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — Smoke test + summary
# ─────────────────────────────────────────────────────────────────────────────

def step7_summary(build_ok: bool):
    step(7, "Summary")

    space_url  = f"https://huggingface.co/spaces/{SPACE_ID}"
    direct_url = f"https://{SPACE_ID.replace('/', '-')}.hf.space"

    if build_ok:
        info(f"Smoke-testing {direct_url} ...")
        for attempt in range(4):
            try:
                r = requests.get(direct_url, timeout=25, allow_redirects=True)
                if r.status_code < 400:
                    ok(f"HTTP {r.status_code} — Space is responding!")
                    break
                warn(f"HTTP {r.status_code} (attempt {attempt+1}/4)")
            except Exception as e:
                warn(f"Not ready yet ({attempt+1}/4): {type(e).__name__}")
            time.sleep(15)

    print(f"""
{B}{G}{'═'*56}
  🎉 DEPLOYMENT {"COMPLETE" if build_ok else "UPLOADED (build may still run)"}
{'═'*56}{E}

  🌐 Space URL  : {space_url}
  🔗 Direct URL : {direct_url}
  📋 Build logs : {space_url}?logs=build
  ⚙️  Settings   : {space_url}/settings

{B}  HOW TO USE THE APP:{E}
  1. Open the Space URL above
  2. Go to ⚡ Modal Setup tab → enter Modal Token ID + Secret
  3. Click 📦 Install Modal → ✅ Verify Token
  4. Upload videos in 🎬 Dataset tab
  5. Set LoRA config in 🔧 Training Config tab
  6. Click ⚡ Submit Modal Job in 🚀 Launch tab
  7. Watch logs stream live — checkpoints auto-upload to HF

{B}  NEED GPU HARDWARE ON THE SPACE ITSELF?{E}
  {space_url}/settings → Hardware → T4 Small
  (Modal AI handles GPU — so Space hardware can stay on CPU)

{'═'*56}
""")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print(f"""
{B}{C}{'═'*56}
  ⚡ WAN 2.1 T2V StyleTuner — Auto-Deploy to HF Space
  Space  : https://huggingface.co/spaces/{SPACE_ID}
  Source : {GITHUB_REPO}
  HF key : {HF_TOKEN[:12]}...
{'═'*56}{E}
""")

    api      = step1_validate()
    repo     = step2_clone()
    step3_patch(repo)
    step4_upload(api, repo)
    step5_secrets()
    build_ok = step6_wait()
    step7_summary(build_ok)


if __name__ == "__main__":
    main()
