"""CPU-only checks of the vLLM plugin's guards (tpc/head/plugin/tpc_head_plugin.py), with a stand-in for vLLM."""
import importlib.util
import logging
import sys
import types
from pathlib import Path

import pytest
torch = pytest.importorskip("torch")

PLUGIN = Path(__file__).resolve().parent.parent / "tpc" / "head" / "plugin" / "tpc_head_plugin.py"


def fake_vllm(monkeypatch, version):
    """Just enough of vLLM 0.35.0 for register(): the modules it imports and the three methods it replaces."""
    calls = []

    class GPUModelRunner:
        def load_model(self):
            calls.append("load")

        def sample(self, hidden_states, batch, grammar):
            calls.append("sample")
            return "vllm's own path"

        def on_target_weights_replaced(self):
            calls.append("replaced")

    names = ["vllm", "vllm.logger", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu", "vllm.v1.worker.gpu.input_batch",
             "vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu.sample", "vllm.v1.worker.gpu.sample.output",
             "vllm.v1.worker.gpu.sample.sampler", "vllm.v1.worker.gpu.spec_decode", "vllm.v1.worker.gpu.spec_decode.rejection_sampler",
             "vllm.v1.worker.gpu.spec_decode.speculator"]
    mods = {n: types.ModuleType(n) for n in names}
    mods["vllm"].__version__ = version
    mods["vllm.logger"].init_logger = logging.getLogger
    mods["vllm.v1.worker.gpu.input_batch"].get_num_sampled_and_rejected = None
    mods["vllm.v1.worker.gpu.model_runner"].GPUModelRunner = GPUModelRunner
    mods["vllm.v1.worker.gpu.sample.output"].SamplerOutput = None
    mods["vllm.v1.worker.gpu.sample.sampler"].Sampler = type("Sampler", (), {})
    mods["vllm.v1.worker.gpu.spec_decode.rejection_sampler"].gather_draft_sampled = None
    mods["vllm.v1.worker.gpu.spec_decode.rejection_sampler"].RejectionSampler = type("RejectionSampler", (), {})
    mods["vllm.v1.worker.gpu.spec_decode.speculator"].DraftModelSpeculator = type("DraftModelSpeculator", (), {"sample_draft": lambda self, *a: "vllm's draft"})
    for n, m in mods.items():
        monkeypatch.setitem(sys.modules, n, m)
    monkeypatch.setenv("TPC_HEAD", "1")
    monkeypatch.delenv("TPC_HEAD_VERIFY", raising=False)
    monkeypatch.delenv("TPC_HEAD_STATS", raising=False)
    spec = importlib.util.spec_from_file_location("tpc_head_plugin_under_test", PLUGIN)
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    return plugin, GPUModelRunner, calls


def runner_with_head(cls, k=256):
    r = cls()
    r.sampler = None
    r._head = types.SimpleNamespace(k=k, h=types.SimpleNamespace(w=torch.zeros(16, k, dtype=torch.bfloat16)))
    r._head_stats = {"two_pass_steps": 0, "two_pass_rows": 0, "fallback_steps": 0}
    return r


def test_another_vllm_version_is_refused_and_left_untouched(monkeypatch):
    plugin, cls, _ = fake_vllm(monkeypatch, "0.36.0")
    before = cls.sample
    with pytest.raises(RuntimeError, match="0.36.0"):
        plugin.register()
    assert cls.sample is before


def test_does_nothing_unless_switched_on(monkeypatch):
    plugin, cls, _ = fake_vllm(monkeypatch, "0.36.0")
    monkeypatch.delenv("TPC_HEAD")
    before = cls.sample
    plugin.register()
    assert cls.sample is before


def test_replaced_weights_switch_the_head_off(monkeypatch):
    plugin, cls, calls = fake_vllm(monkeypatch, "0.35.0")
    plugin.register()
    r = runner_with_head(cls)
    r.on_target_weights_replaced()
    assert r._head is None and calls == ["replaced"]
    assert r.sample(torch.zeros(1, 256, dtype=torch.bfloat16), None, None) == "vllm's own path"
    assert r._head_stats["fallback_steps"] == 1


@pytest.mark.parametrize("hidden", [torch.zeros(1, 256, dtype=torch.float16), torch.zeros(1, 128, dtype=torch.bfloat16)])
def test_unexpected_hidden_states_take_vllms_path(monkeypatch, hidden):
    plugin, cls, calls = fake_vllm(monkeypatch, "0.35.0")
    plugin.register()
    r = runner_with_head(cls)
    assert r.sample(hidden, None, None) == "vllm's own path"
    assert calls == ["sample"] and r._head_stats["fallback_steps"] == 1


def test_lora_is_refused(monkeypatch):
    plugin, cls, _ = fake_vllm(monkeypatch, "0.35.0")
    plugin.register()
    r = cls()
    r.lora_config, r.vocab_size = object(), 16
    r.model = types.SimpleNamespace(lm_head=types.SimpleNamespace(weight=torch.zeros(16, 256, dtype=torch.bfloat16)),
                                    logits_processor=types.SimpleNamespace(scale=1.0, soft_cap=None))
    with pytest.raises(RuntimeError, match="LoRA"):
        r.load_model()
