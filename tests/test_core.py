"""
Tests for WAN 2.1 StyleTuner (CPU, no GPU required)
"""

import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


# ─────────────────────────────────────────────────────────────────────────────
# Debug System Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDebugSystem:
    def test_singleton(self):
        from app import DebugSystem
        a = DebugSystem()
        b = DebugSystem()
        assert a is b

    def test_log_capture(self):
        from app import DebugSystem
        dbg = DebugSystem()
        dbg.clear()
        dbg.info("test message xyz")
        log = dbg.get_log_text()
        assert "test message xyz" in log

    def test_exception_capture(self):
        from app import DebugSystem
        dbg = DebugSystem()
        dbg.clear()
        try:
            raise ValueError("intentional test error")
        except ValueError as e:
            dbg.exception("caught", e)
        log = dbg.get_log_text()
        assert "intentional test error" in log


# ─────────────────────────────────────────────────────────────────────────────
# Training Config Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestTrainingConfig:
    def test_defaults(self):
        from app import TrainingConfig
        cfg = TrainingConfig()
        assert cfg.batch_size == 1
        assert cfg.lora.r == 16
        assert cfg.optimizer == "adamw_bnb_8bit"
        assert cfg.mixed_precision == "bf16"

    def test_to_dict(self):
        from app import TrainingConfig
        cfg = TrainingConfig()
        d = cfg.to_dict()
        assert isinstance(d, dict)
        assert "lora" in d
        assert isinstance(d["lora"], dict)
        assert d["lora"]["r"] == 16

    def test_save_load(self):
        from app import TrainingConfig
        cfg = TrainingConfig()
        cfg.max_train_steps = 999
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/test_config.json"
            cfg.save(path)
            assert Path(path).exists()
            with open(path) as f:
                loaded = json.load(f)
            assert loaded["max_train_steps"] == 999


# ─────────────────────────────────────────────────────────────────────────────
# Dataset Pipeline Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDatasetPipeline:
    def test_validate_nonexistent(self):
        from app import DatasetPipeline
        with tempfile.TemporaryDirectory() as tmp:
            dp = DatasetPipeline(tmp)
            valid, errors = dp.validate_videos(["nonexistent.mp4"])
            assert len(valid) == 0
            assert len(errors) == 1

    def test_validate_wrong_extension(self, tmp_path):
        from app import DatasetPipeline
        fake = tmp_path / "video.txt"
        fake.write_text("not a video")
        dp = DatasetPipeline(str(tmp_path))
        valid, errors = dp.validate_videos([str(fake)])
        assert len(valid) == 0
        assert "Unsupported format" in errors[0]

    def test_auto_caption(self, tmp_path):
        from app import DatasetPipeline
        dp = DatasetPipeline(str(tmp_path))
        caps = dp.auto_caption(["clip_001.mp4", "clip_002.mp4"], style_prompt="anime style")
        assert "clip_001.mp4" in caps
        assert "anime style" in caps["clip_001.mp4"]

    def test_get_stats_empty(self, tmp_path):
        from app import DatasetPipeline
        dp = DatasetPipeline(str(tmp_path))
        stats = dp.get_stats()
        assert stats["total_clips"] == 0
        assert not stats["ready"]


# ─────────────────────────────────────────────────────────────────────────────
# Environment Detector Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestEnvironmentDetector:
    def test_detect_returns_enum(self):
        from app import EnvironmentDetector, RuntimeEnvironment
        env = EnvironmentDetector.detect()
        assert isinstance(env, RuntimeEnvironment)

    def test_gpu_info_returns_dict(self):
        from app import EnvironmentDetector
        info = EnvironmentDetector.get_gpu_info()
        assert "name" in info
        assert "available" in info


# ─────────────────────────────────────────────────────────────────────────────
# Optimizer Factory Tests (CPU)
# ─────────────────────────────────────────────────────────────────────────────

class TestOptimizerFactory:
    def test_adamw_torch(self):
        import torch
        from train_wan21 import OptimizerFactory
        model = torch.nn.Linear(10, 10)
        opt = OptimizerFactory.create(model.parameters(), "adamw_torch", lr=1e-4)
        assert opt is not None

    def test_fallback_on_unknown(self):
        import torch
        from train_wan21 import OptimizerFactory
        model = torch.nn.Linear(10, 10)
        opt = OptimizerFactory.create(model.parameters(), "nonexistent_opt", lr=1e-4)
        assert opt is not None


# ─────────────────────────────────────────────────────────────────────────────
# LoRA Injector Tests (CPU, no actual model)
# ─────────────────────────────────────────────────────────────────────────────

class TestLoRAInjector:
    def test_init(self):
        from train_wan21 import LoRAInjector
        inj = LoRAInjector(r=8, lora_alpha=16)
        assert inj.r == 8
        assert inj.lora_alpha == 16

    def test_target_modules_default(self):
        from train_wan21 import LoRAInjector
        inj = LoRAInjector()
        assert "q_proj" in inj.target_modules
        assert "v_proj" in inj.target_modules


# ─────────────────────────────────────────────────────────────────────────────
# Memory Profiler Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestMemoryProfiler:
    def test_snapshot_no_gpu(self):
        from train_wan21 import MemoryProfiler
        prof = MemoryProfiler()
        result = prof.snapshot("test")
        # On CPU-only CI: should return empty dict
        assert isinstance(result, dict)

    def test_context_manager(self):
        from train_wan21 import MemoryProfiler
        prof = MemoryProfiler()
        with prof.track("test_section"):
            x = [i**2 for i in range(1000)]
        assert True  # no exception


# ─────────────────────────────────────────────────────────────────────────────
# Style Tuner Artifact Generation
# ─────────────────────────────────────────────────────────────────────────────

class TestStyleTunerTrainer:
    def test_modal_script_generation(self):
        from app import StyleTunerTrainer, TrainingConfig, HFManager, GitHubManager
        cfg = TrainingConfig()
        trainer = StyleTunerTrainer(cfg, HFManager(), GitHubManager())
        script = trainer.build_modal_script()
        assert "modal.App" in script
        assert "wan21-styletuner" in script
        assert "train()" in script

    def test_colab_notebook_generation(self):
        from app import StyleTunerTrainer, TrainingConfig, HFManager, GitHubManager
        cfg = TrainingConfig()
        trainer = StyleTunerTrainer(cfg, HFManager(), GitHubManager())
        nb = trainer.build_colab_notebook()
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) > 0
        assert nb["metadata"]["accelerator"] == "GPU"
