---
title: WAN 2.1 T2V StyleTuner
emoji: ⚡
colorFrom: purple
colorTo: cyan
sdk: docker
pinned: true
license: apache-2.0
app_port: 7860
tags:
  - video-generation
  - style-transfer
  - fine-tuning
  - lora
  - wan2.1
  - text-to-video
---

# ⚡ WAN 2.1 T2V 1.3B StyleTuner

**Style-tune the WAN 2.1 Text-to-Video model on your own video dataset using PEFT LoRA — runs on Modal AI or Google Colab T4.**

---

## 🎮 What is this?

A production-grade Gradio app for fine-tuning the [WAN 2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) model to learn a specific visual style from your video dataset.

Think of it like teaching the model to speak your visual language.

---

## ✨ Features

| Feature | Details |
|---------|---------|
| **Model** | WAN 2.1 T2V 1.3B (Wan-AI) |
| **Fine-tuning** | PEFT LoRA (r=4–128) |
| **Optimizer** | BitsAndBytes 8-bit AdamW (saves ~4GB VRAM) |
| **Precision** | BF16/FP16 mixed precision |
| **Memory** | Gradient checkpointing + xFormers + Flash Attention 2 |
| **Runtime** | Modal AI (A10G/A100) or Google Colab (T4) |
| **Storage** | HuggingFace XET (large checkpoint deduplication) |
| **Version control** | GitHub Actions CI/CD |

---

## 🚀 Quick Start

### Option A: HuggingFace Spaces (this app)
Just click **Use in Space** and follow the in-app walkthrough.

### Option B: Local / Colab
```bash
git clone https://github.com/YOUR_USERNAME/wan21-styletuner
cd wan21-styletuner
pip install -r requirements.txt
python app.py
```

### Option C: Modal AI
```bash
pip install modal
modal run modal_deploy.py
```

---

## 📋 Walkthrough (5 steps)

1. **Environment** — Choose Modal AI or Colab T4, install dependencies
2. **Dataset** — Upload your videos (MP4/MOV/AVI), auto-extract clips
3. **Config** — Set LoRA rank, learning rate, steps
4. **HuggingFace** — Validate your token, pick a repo for checkpoints
5. **Train** — Launch! Monitor live loss in the Debug tab

---

## 📦 Memory Requirements

| GPU | VRAM | Supported |
|-----|------|-----------|
| Tesla T4 | 16GB | ✅ (batch=1, r≤32) |
| A10G | 24GB | ✅ (batch=2, r≤64) |
| A100 | 40–80GB | ✅ (batch=4+, r≤128) |
| RTX 3090/4090 | 24GB | ✅ |
| < 15GB | — | ❌ |

---

## 🔑 Tokens

Set your tokens in the **Environment** tab:
- **HuggingFace (Write)**: for downloading WAN 2.1 and uploading checkpoints
- **GitHub (Classic)**: for version-controlling your configs and checkpoints

---

## 📁 Project Structure

```
wan21-styletuner/
├── app.py                    # Gradio UI
├── src/
│   └── train_wan21.py        # Training engine (PEFT + LoRA)
├── modal_deploy.py           # Modal AI deployment
├── docker/
│   └── Dockerfile            # HF Spaces Docker image
├── docker-compose.yml        # Docker Compose for local/Spaces
├── configs/
│   └── training_config.json  # Auto-generated training config
├── requirements.txt
└── .github/workflows/ci.yml  # GitHub Actions CI/CD
```

---

## 📄 License

Apache 2.0 — see LICENSE

---

*Built with ❤️ using PEFT, diffusers, bitsandbytes, and Modal AI*
