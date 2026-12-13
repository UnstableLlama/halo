#!/usr/bin/env python
"""LoRA on the stacked expert banks of an EXL3 MoE: PEFT wraps each bank in ``Exl3LinearBankLora``, the adapted
model computes what its dense twin does with every expert's ``scaling * A @ B`` merged in, only the factors train,
the adapter saves and restores under stock PEFT key names, and the streaming merge folds it into the dense
checkpoint the conversion was made from."""

import os

import pytest
import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from halo.checkpoint.adapters import is_expert_lora_key
from halo.checkpoint.tools.adapter_merge import merge_peft_adapter
from halo.kernels.exl3.experts import Exl3LinearBank
from halo.model_loading.exl3_expert_lora import Exl3LinearBankLora, register_exl3_expert_lora
from halo.model_loading.model_preparation import auto_load_model
from tests.common.exl3_checkpoints import (
    TINY_MOE_EXPERTS,
    TINY_MOE_LAYERS,
    build_tiny_qwen3_moe,
    write_exl3_twin,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_TARGETS = r".*\.experts\.(gate_proj|up_proj|down_proj)"
_TARGETS_WITH_ATTENTION = r".*\.(q_proj|v_proj|experts\.(gate_proj|up_proj|down_proj))"
_RANK, _ALPHA = 8, 32
_HIDDEN, _INTERMEDIATE = 128, 72


@pytest.fixture
def twin(tmp_path):
    dense = build_tiny_qwen3_moe()
    write_exl3_twin(dense, str(tmp_path))
    return dense, str(tmp_path)


def _gemma4_twin(tmp_path, *, expert_projections=_PROJECTIONS):
    """A family that stores each bank fused, gate's rows before up's, under the expert container's own path."""
    torch.manual_seed(0)
    dense = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"]).eval()
    directory = tmp_path / "gemma4"
    directory.mkdir(exist_ok=True)
    write_exl3_twin(dense, str(directory), expert_projections=expert_projections)
    return dense, str(directory)


def _adapted(directory: str, **lora):
    model = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float32)
    config = LoraConfig(**{"r": _RANK, "lora_alpha": _ALPHA, "target_modules": _TARGETS, **lora})
    register_exl3_expert_lora(model, config)
    return get_peft_model(model, config)


def _bank_adapters(model) -> dict[str, Exl3LinearBankLora]:
    return {name: module for name, module in model.named_modules() if isinstance(module, Exl3LinearBankLora)}


def _randomize_second_factors(model) -> None:
    generator = torch.Generator().manual_seed(13)
    with torch.no_grad():
        for adapter in _bank_adapters(model).values():
            factor = adapter.lora_B["default"].weight
            factor.copy_(torch.randn(factor.shape, generator=generator) * 0.05)


def _merge_into(dense, model) -> None:
    """Add each bank adapter's delta to ``dense``'s stacked expert weights, ``[expert, out, in]``, gate rows first."""
    with torch.no_grad():
        for layer_idx, layer in enumerate(dense.model.layers):
            deltas = {}
            for projection in _PROJECTIONS:
                adapter = model.get_submodule(f"base_model.model.model.layers.{layer_idx}.mlp.experts.{projection}")
                product = adapter.lora_A["default"].weight @ adapter.lora_B["default"].weight
                deltas[projection] = adapter.scaling["default"] * product.transpose(1, 2)
            layer.mlp.experts.gate_up_proj += torch.cat([deltas["gate_proj"], deltas["up_proj"]], dim=1)
            layer.mlp.experts.down_proj += deltas["down_proj"]


def test_peft_wraps_every_bank_at_the_projections_own_width(twin):
    dense, directory = twin
    model = _adapted(directory)

    adapters = _bank_adapters(model)
    assert len(adapters) == TINY_MOE_LAYERS * 3
    assert all(isinstance(adapter.get_base_layer(), Exl3LinearBank) for adapter in adapters.values())
    down = model.get_submodule("base_model.model.model.layers.1.mlp.experts.down_proj")
    # The trellis pads 72 to 128; the factors do not.
    assert down.get_base_layer().padded_in_features == 128
    assert down.lora_A["default"].weight.shape == (TINY_MOE_EXPERTS, _INTERMEDIATE, _RANK)
    assert down.lora_B["default"].weight.shape == (TINY_MOE_EXPERTS, _RANK, _HIDDEN)
    assert down.scaling["default"] == _ALPHA / _RANK
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    assert len(trainable) == TINY_MOE_LAYERS * 3 * 2 and all(".lora_" in name for name in trainable)

    input_ids = torch.randint(0, 384, (2, 9), generator=torch.Generator().manual_seed(1))
    # The second factor starts at zero, so the adapted model still computes the base.
    torch.testing.assert_close(model(input_ids).logits, dense(input_ids).logits, rtol=2e-3, atol=2e-3)


def test_the_adapted_model_computes_the_dense_twin_with_the_deltas_merged(twin):
    dense, directory = twin
    model = _adapted(directory).eval()
    _randomize_second_factors(model)
    input_ids = torch.randint(0, 384, (2, 9), generator=torch.Generator().manual_seed(1))
    unmerged = dense(input_ids).logits
    adapted = model(input_ids).logits
    assert (adapted - unmerged).abs().max() > 1e-2

    _merge_into(dense, model)
    torch.testing.assert_close(adapted, dense(input_ids).logits, rtol=2e-3, atol=2e-3)
    with model.disable_adapter():
        torch.testing.assert_close(model(input_ids).logits, unmerged, rtol=2e-3, atol=2e-3)


def test_gradients_reach_both_factors_and_nothing_else(twin):
    _, directory = twin
    model = _adapted(directory)
    _randomize_second_factors(model)
    input_ids = torch.randint(0, 384, (2, 9), generator=torch.Generator().manual_seed(2))
    model(input_ids=input_ids, labels=input_ids).loss.backward()

    graded = {name for name, parameter in model.named_parameters() if parameter.grad is not None}
    assert graded == {name for name, _ in model.named_parameters() if ".lora_" in name}
    for kind in ("lora_A", "lora_B"):
        gradients = [p.grad for name, p in model.named_parameters() if f".{kind}." in name]
        assert all(gradient.isfinite().all() for gradient in gradients)
        assert all(gradient.abs().sum() > 0 for gradient in gradients), kind


def test_the_adapter_saves_and_restores_under_stock_peft_keys(twin, tmp_path):
    _, directory = twin
    model = _adapted(directory).eval()
    _randomize_second_factors(model)
    input_ids = torch.randint(0, 384, (2, 9), generator=torch.Generator().manual_seed(1))
    expected = model(input_ids).logits
    saved = str(tmp_path / "adapter")
    model.save_pretrained(saved)

    state = load_file(os.path.join(saved, "adapter_model.safetensors"))
    assert len(state) == TINY_MOE_LAYERS * 3 * 2
    assert all(key.endswith((".lora_A.weight", ".lora_B.weight")) for key in state)
    # A key Halo's savers would take for a native EP expert adapter is written in another format.
    assert not any(is_expert_lora_key(key) for key in state)
    key = "base_model.model.model.layers.0.mlp.experts.up_proj.lora_A.weight"
    assert state[key].shape == (TINY_MOE_EXPERTS, _HIDDEN, _RANK)

    restored = _adapted(directory).eval()
    assert (restored(input_ids).logits - expected).abs().max() > 1e-2
    result = set_peft_model_state_dict(restored, state)
    assert not result.unexpected_keys and not [key for key in result.missing_keys if ".lora_" in key]
    assert torch.equal(restored(input_ids).logits, expected)


def test_a_bank_is_not_adaptable_until_the_layer_is_registered(twin):
    _, directory = twin
    model = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float32)
    with pytest.raises(ValueError, match="Exl3LinearBank"):
        get_peft_model(model, LoraConfig(r=_RANK, target_modules=_TARGETS))


def test_registration_leaves_a_model_without_stacked_banks_alone():
    config = LoraConfig(r=_RANK, target_modules=["q_proj"])
    register_exl3_expert_lora(torch.nn.Linear(4, 4), config)
    assert not config._custom_modules


@pytest.mark.parametrize(
    ("lora", "message"),
    [
        ({"r": 4}, "positive multiple of 8"),
        ({"use_dora": True}, "use_dora is not implemented"),
        ({"lora_bias": True}, "lora_bias is not implemented"),
        ({"init_lora_weights": "gaussian"}, "init_lora_weights is not implemented"),
    ],
)
def test_settings_the_stacked_factors_do_not_implement_are_refused(twin, lora, message):
    _, directory = twin
    model = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float32)
    config = LoraConfig(**{"r": _RANK, "target_modules": _TARGETS, **lora})
    register_exl3_expert_lora(model, config)
    with pytest.raises(ValueError, match=message):
        get_peft_model(model, config)


def test_a_bank_adapter_refuses_to_merge_and_unmerge(twin):
    _, directory = twin
    model = _adapted(directory)
    with pytest.raises(NotImplementedError, match="dense checkpoint"):
        model.merge_and_unload()
    adapter = next(iter(_bank_adapters(model).values()))
    with pytest.raises(NotImplementedError, match="never merged"):
        adapter.unmerge()


def _saved_adapter(directory: str, tmp_path, **lora) -> tuple[str, torch.Tensor, torch.Tensor]:
    """A randomized adapter over the twin at ``directory``, saved; with the input it was run on and its logits."""
    model = _adapted(directory, **lora).eval()
    generator = torch.Generator().manual_seed(13)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_B." in name:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.05)
    input_ids = torch.randint(0, model.config.vocab_size, (2, 9), generator=torch.Generator().manual_seed(1))
    adapter_dir = str(tmp_path / "adapter")
    model.save_pretrained(adapter_dir)
    return adapter_dir, input_ids, model(input_ids).logits


@pytest.mark.parametrize("build_twin", [lambda tmp_path: None, _gemma4_twin], ids=["per-expert keys", "fused keys"])
@pytest.mark.parametrize(
    "lora",
    [
        {},
        {"target_modules": _TARGETS_WITH_ATTENTION},
        {"use_rslora": True},
        {"target_modules": r".*\.experts\.down_proj"},
        {"target_modules": r".*\.experts\.gate_proj"},
    ],
    ids=["experts", "experts and attention", "rslora", "down only", "gate only"],
)
def test_the_streaming_merge_folds_a_bank_adapter_into_the_dense_checkpoint(twin, tmp_path, build_twin, lora):
    dense, directory = build_twin(tmp_path) or twin
    dense_dir, merged_dir = str(tmp_path / "dense"), str(tmp_path / "merged")
    dense.save_pretrained(dense_dir)
    adapter_dir, input_ids, adapted = _saved_adapter(directory, tmp_path, **lora)
    assert (adapted - dense(input_ids).logits).abs().max() > 1e-2

    merge_peft_adapter(adapter_dir, merged_dir, base_model=dense_dir, verbose=False)

    merged = AutoModelForCausalLM.from_pretrained(merged_dir, dtype=torch.float32).eval()
    assert not any(isinstance(module, Exl3LinearBank) for module in merged.modules())
    assert {name: p.shape for name, p in merged.named_parameters()} == {
        name: p.shape for name, p in dense.named_parameters()
    }
    torch.testing.assert_close(merged(input_ids).logits, adapted, rtol=2e-3, atol=2e-3)


def test_w1_w3_w2_bank_adapter_merges_into_fused_dense_base(tmp_path):
    dense, directory = _gemma4_twin(tmp_path, expert_projections=("w1", "w3", "w2"))
    dense_dir, merged_dir = str(tmp_path / "dense"), str(tmp_path / "merged")
    dense.save_pretrained(dense_dir)
    adapter_dir, input_ids, adapted = _saved_adapter(directory, tmp_path, target_modules=r".*\.experts\.(w1|w3|w2)")
    assert (adapted - dense(input_ids).logits).abs().max() > 1e-2

    merge_peft_adapter(adapter_dir, merged_dir, base_model=dense_dir, verbose=False)
    merged = AutoModelForCausalLM.from_pretrained(merged_dir, dtype=torch.float32).eval()
    torch.testing.assert_close(merged(input_ids).logits, adapted, rtol=2e-3, atol=2e-3)


def test_a_bank_adapter_does_not_merge_into_its_exl3_base(twin, tmp_path):
    _, directory = twin
    adapter_dir, _, _ = _saved_adapter(directory, tmp_path)
    merged_dir = tmp_path / "merged"
    for options in ({}, {"streaming": True}):
        with pytest.raises(ValueError, match="base_model"):
            merge_peft_adapter(adapter_dir, str(merged_dir), verbose=False, **options)
        assert not merged_dir.exists()


def test_a_bank_adapter_of_another_family_layout_is_refused(twin, tmp_path):
    dense, directory = twin
    dense_dir = str(tmp_path / "dense")
    dense.save_pretrained(dense_dir)
    adapter_dir, _, _ = _saved_adapter(directory, tmp_path)
    path = os.path.join(adapter_dir, "adapter_model.safetensors")
    save_file({key.replace(".experts.", ".routed."): value for key, value in load_file(path).items()}, path)
    with pytest.raises(ValueError, match="another model family"):
        merge_peft_adapter(adapter_dir, str(tmp_path / "merged"), base_model=dense_dir, verbose=False)
    assert not (tmp_path / "merged").exists()


def test_gpt_oss_end_to_end_load_lora_backward_and_streaming_merge(tmp_path):
    torch.manual_seed(0)
    dense = tiny_family_model(TINY_MOE_FAMILIES["gpt_oss"]).eval()
    exl3_dir, dense_dir, merged_dir = str(tmp_path / "exl3"), str(tmp_path / "dense"), str(tmp_path / "merged")
    os.makedirs(exl3_dir)
    write_exl3_twin(dense, exl3_dir)
    dense.save_pretrained(dense_dir)

    adapter_dir, input_ids, adapted = _saved_adapter(
        exl3_dir, tmp_path, target_modules=r".*\.(q_proj|v_proj|experts\.(gate_proj|up_proj|down_proj))"
    )
    assert (adapted - dense(input_ids).logits).abs().max() > 1e-2

    merge_peft_adapter(adapter_dir, merged_dir, base_model=dense_dir, verbose=False)
    merged = AutoModelForCausalLM.from_pretrained(merged_dir, dtype=torch.float32).eval()
    torch.testing.assert_close(merged(input_ids).logits, adapted, rtol=3e-3, atol=3e-3)


def test_nemotron_h_end_to_end_load_lora_backward_and_streaming_merge(tmp_path):
    torch.manual_seed(0)
    dense = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).eval()
    exl3_dir, dense_dir, merged_dir = str(tmp_path / "exl3"), str(tmp_path / "dense"), str(tmp_path / "merged")
    os.makedirs(exl3_dir)
    write_exl3_twin(dense, exl3_dir)
    dense.save_pretrained(dense_dir)

    # Inject a sibling vision_model EXL3 key to verify text-only loads ignore absent non-text towers.
    shard = os.path.join(exl3_dir, "model.safetensors")
    state = load_file(shard)
    sample = next(k for k in state if k.endswith(".trellis"))
    state["vision_model.blocks.0.attn.q_proj.trellis"] = state[sample].clone()
    save_file(state, shard, metadata={"format": "pt"})

    adapter_dir, input_ids, adapted = _saved_adapter(
        exl3_dir, tmp_path, target_modules=r".*\.(q_proj|v_proj|experts\.(up_proj|down_proj))"
    )
    assert (adapted - dense(input_ids).logits).abs().max() > 1e-2

    merge_peft_adapter(adapter_dir, merged_dir, base_model=dense_dir, verbose=False)
    merged = AutoModelForCausalLM.from_pretrained(merged_dir, dtype=torch.float32).eval()
    torch.testing.assert_close(merged(input_ids).logits, adapted, rtol=3e-3, atol=3e-3)


def test_nemotron_h_omni_text_only_exl3_streaming_merge_into_composite_base(tmp_path):
    torch.manual_seed(0)
    composite = tiny_family_model(TINY_MOE_VLM_FAMILIES["nemotron_h_omni"]).eval()
    exl3_dir, dense_dir, merged_dir = str(tmp_path / "exl3"), str(tmp_path / "dense"), str(tmp_path / "merged")
    os.makedirs(exl3_dir)
    write_exl3_twin(composite, exl3_dir)
    composite.save_pretrained(dense_dir)

    model = auto_load_model(exl3_dir, text_only=True, dtype=torch.float32)
    config = LoraConfig(r=_RANK, lora_alpha=_ALPHA, target_modules=["q_proj", "v_proj", "up_proj", "down_proj"])
    register_exl3_expert_lora(model, config)
    peft_model = get_peft_model(model, config).eval()
    generator = torch.Generator().manual_seed(13)
    with torch.no_grad():
        for name, parameter in peft_model.named_parameters():
            if ".lora_B." in name:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.05)
    input_ids = torch.randint(0, peft_model.config.vocab_size, (2, 9), generator=torch.Generator().manual_seed(1))
    adapted = peft_model(input_ids).logits
    assert (adapted - composite.language_model(input_ids).logits).abs().max() > 1e-2

    adapter_dir = str(tmp_path / "adapter")
    peft_model.save_pretrained(adapter_dir)
    merge_peft_adapter(adapter_dir, merged_dir, base_model=dense_dir, verbose=False)

    merged = auto_load_model(merged_dir, text_only=True, dtype=torch.float32).eval()
    torch.testing.assert_close(merged(input_ids).logits, adapted, rtol=3e-3, atol=3e-3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
