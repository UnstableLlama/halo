#!/usr/bin/env python
"""An EXL3 conversion of a MoE family under ``from_pretrained``: each stacked expert container arrives as an
``Exl3Experts`` filled from the checkpoint's per-expert keys, and the model computes what its dense twin does."""

import os

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from halo.kernels.exl3.experts import Exl3Experts
from halo.kernels.exl3.linear import Exl3Linear
from tests.common.exl3_checkpoints import (
    TINY_MOE_EXPERTS,
    TINY_MOE_LAYERS,
    build_tiny_qwen3_moe,
    write_exl3_twin,
)

_DENSE_LINEARS = TINY_MOE_LAYERS * 4 + 1


@pytest.fixture
def twin(tmp_path):
    dense = build_tiny_qwen3_moe()
    write_exl3_twin(dense, str(tmp_path))
    return dense, str(tmp_path)


def _rewrite(directory: str, edit) -> None:
    path = os.path.join(directory, "model.safetensors")
    save_file(edit(load_file(path)), path, metadata={"format": "pt"})


@pytest.mark.parametrize("projections", [("gate_proj", "up_proj", "down_proj"), ("w1", "w3", "w2")])
def test_expert_banks_load_quantized_and_match_the_dense_twin(tmp_path, projections):
    dense = build_tiny_qwen3_moe()
    write_exl3_twin(dense, str(tmp_path), expert_projections=projections)
    model = AutoModelForCausalLM.from_pretrained(str(tmp_path), dtype=torch.float32).eval()

    banks = [layer.mlp.experts for layer in model.model.layers]
    assert all(isinstance(bank, Exl3Experts) for bank in banks)
    assert all(bank.num_experts == TINY_MOE_EXPERTS and bank.projection_names == projections for bank in banks)
    quantized = [module for module in model.modules() if isinstance(module, Exl3Linear)]
    assert len(quantized) == _DENSE_LINEARS
    assert all(module.trellis.device.type == "cpu" and module.dense_dtype == torch.float32 for module in quantized)
    # The load folds each bank's per-expert linears into one stacked bank per projection.
    assert all(bank.is_stacked for bank in banks)
    stored = load_file(os.path.join(str(tmp_path), "model.safetensors"))
    for expert_idx in range(TINY_MOE_EXPERTS):
        key = f"model.layers.1.mlp.experts.{expert_idx}.{projections[2]}"
        down = banks[1].get_submodule(projections[2])
        assert torch.equal(down.trellis[expert_idx], stored[f"{key}.trellis"])
        assert torch.equal(down.svh[expert_idx], stored[f"{key}.svh"])
    assert not any("experts" in name for name, _ in model.named_parameters())

    input_ids = torch.randint(0, 384, (2, 9), generator=torch.Generator().manual_seed(1))
    expected = dense(input_ids).logits
    torch.testing.assert_close(model(input_ids).logits, expected, rtol=2e-3, atol=2e-3)
    # The twin's logits depend on its expert weights, so the match above is one the banks had to earn.
    with torch.no_grad():
        dense.model.layers[0].mlp.experts.down_proj.mul_(-1)
    assert (dense(input_ids).logits - expected).abs().max() > 1e-2


def test_gradients_reach_the_input_of_an_expert_bank(twin):
    _, directory = twin
    model = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float32)
    seen = []
    handle = model.model.layers[1].mlp.experts.register_forward_pre_hook(
        lambda module, args: (args[0].retain_grad(), seen.append(args[0]))[0]
    )
    input_ids = torch.randint(0, 384, (1, 7), generator=torch.Generator().manual_seed(2))
    model(input_ids=input_ids, labels=input_ids).loss.backward()
    handle.remove()

    assert seen[0].shape == (7, 128)
    assert torch.isfinite(seen[0].grad).all() and seen[0].grad.abs().max() > 0
    assert model.model.embed_tokens.weight.grad.abs().max() > 0


def test_a_bank_missing_one_projection_of_one_expert_is_refused(twin):
    _, directory = twin
    dropped = "model.layers.0.mlp.experts.2.up_proj."
    _rewrite(directory, lambda state: {key: value for key, value in state.items() if not key.startswith(dropped)})
    with pytest.raises(ValueError, match=r"model\.layers\.0\.mlp\.experts: .* experts \[2\] lack one of"):
        AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float32)


def test_a_bank_missing_a_whole_expert_is_refused(twin):
    _, directory = twin
    dropped = "model.layers.1.mlp.experts.3."
    _rewrite(directory, lambda state: {key: value for key, value in state.items() if not key.startswith(dropped)})
    with pytest.raises(ValueError, match=r"stores EXL3 experts \[0, 1, 2\] for a container of 4"):
        AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float32)


def test_expert_projections_under_mixed_namings_are_refused(twin):
    _, directory = twin
    old = "model.layers.0.mlp.experts.0.gate_proj."
    _rewrite(
        directory,
        lambda state: {key.replace(old, "model.layers.0.mlp.experts.0.w1."): value for key, value in state.items()},
    )
    with pytest.raises(ValueError, match=r"are not one \(gate, up, down\) set"):
        AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float32)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
