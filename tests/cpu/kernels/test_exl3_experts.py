#!/usr/bin/env python
"""``Exl3Experts`` against the stacked Transformers container it stands in for, as loaded (one linear per expert)
and stacked into one bank per projection: the same routed output from the weights its trellises decode to, and
gradients back to the bank's input."""

import pytest
import torch
from transformers import GptOssConfig, NemotronHConfig, Qwen3MoeConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHExperts
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

from halo.kernels.exl3.experts import (
    EXPERT_PROJECTION_NAMES,
    Exl3Experts,
    Exl3LinearBank,
    clamped_swiglu_gate,
)
from halo.kernels.exl3.linear import BackwardWeightHold
from tests.common.exl3_checkpoints import random_exl3_buffers

_EXPERTS = 5


@pytest.fixture(autouse=True)
def _check_hold_clean():
    assert BackwardWeightHold.held_bytes == 0
    yield
    assert BackwardWeightHold.held_bytes == 0


def _buffers(hidden: int, intermediate: int, names: tuple[str, str, str], *, bias: bool = False) -> list[dict]:
    shapes = ((hidden, intermediate), (hidden, intermediate), (intermediate, hidden))
    return [
        {
            name: random_exl3_buffers(*shape, bias=bias, seed=3 * expert_idx + position)
            for position, (name, shape) in enumerate(zip(names, shapes, strict=True))
        }
        for expert_idx in range(_EXPERTS)
    ]


def _pair(
    hidden: int, intermediate: int, names: tuple[str, str, str], *, stack: bool
) -> tuple[Exl3Experts, Qwen3MoeExperts]:
    """The quantized bank, stacked or as loaded, and a dense container holding the weights it decodes to."""
    config = Qwen3MoeConfig(hidden_size=hidden, moe_intermediate_size=intermediate, num_experts=_EXPERTS)
    dense = Qwen3MoeExperts(config)
    quantized = Exl3Experts(hidden, intermediate, dense.act_fn, names, _buffers(hidden, intermediate, names))
    gate_name, up_name, down_name = names
    with torch.no_grad():
        for expert_idx in range(_EXPERTS):
            expert = quantized.get_submodule(str(expert_idx))
            for linear in expert.children():
                linear.dense_dtype = torch.float32
            dense.gate_up_proj[expert_idx] = torch.cat(
                [expert.get_submodule(gate_name).weight, expert.get_submodule(up_name).weight]
            )
            dense.down_proj[expert_idx] = expert.get_submodule(down_name).weight
    if stack:
        assert quantized.stack_experts()
    return quantized, dense


def _routing(tokens: int, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    # Expert 4 is never routed to, so both forwards are exercised with an expert that owns no row.
    index = torch.stack([torch.randperm(_EXPERTS - 1, generator=generator)[:top_k] for _ in range(tokens)])
    return index, torch.rand(tokens, top_k, generator=generator)


_GLU_NAMES = tuple(names for names in EXPERT_PROJECTION_NAMES if len(names) == 3)


@pytest.mark.parametrize("stack", [False, True])
@pytest.mark.parametrize(("hidden", "intermediate"), [(128, 256), (96, 40)])
@pytest.mark.parametrize("names", _GLU_NAMES)
def test_the_bank_computes_what_the_stacked_container_does(hidden, intermediate, names, stack):
    quantized, dense = _pair(hidden, intermediate, names, stack=stack)
    hidden_states = torch.randn(11, hidden, generator=torch.Generator().manual_seed(3))
    index, weights = _routing(11, 2)

    stored = [name for name, _ in quantized.named_buffers() if name.endswith(".trellis")]
    if stack:
        assert stored == [f"{name}.trellis" for name in names]
        assert all(isinstance(quantized.get_submodule(name), Exl3LinearBank) for name in names)
        assert quantized.get_submodule(names[0]).trellis.shape[0] == _EXPERTS
    else:
        assert stored == [f"{expert_idx}.{name}.trellis" for expert_idx in range(_EXPERTS) for name in names]
    assert quantized.is_stacked is stack
    assert (quantized.num_experts, quantized.hidden_dim, quantized.intermediate_dim) == (
        _EXPERTS,
        hidden,
        intermediate,
    )
    assert not list(quantized.parameters())
    expected = dense(hidden_states, index, weights)
    assert expected.abs().max() > 0
    torch.testing.assert_close(quantized(hidden_states, index, weights), expected, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("stack", [False, True])
def test_a_slot_indexed_past_the_last_expert_routes_nowhere(stack):
    quantized, dense = _pair(128, 128, EXPERT_PROJECTION_NAMES[0], stack=stack)
    hidden_states = torch.randn(4, 128, generator=torch.Generator().manual_seed(3), requires_grad=True)
    index = torch.tensor([[0, _EXPERTS], [_EXPERTS, _EXPERTS], [2, 1], [_EXPERTS, 3]])
    weights = torch.ones(4, 2, requires_grad=True)

    output = quantized(hidden_states, index, weights)
    assert torch.equal(output[1], torch.zeros(128)) and output[0].abs().max() > 0
    torch.testing.assert_close(output, dense(hidden_states, index, weights), rtol=1e-3, atol=1e-4)
    grad_h, grad_w = torch.autograd.grad(output.square().sum(), (hidden_states, weights))
    assert torch.equal(grad_h[1], torch.zeros(128)) and grad_h[0].abs().max() > 0
    assert grad_w[1].abs().max() == 0 and grad_w[0, 1] == 0

    nowhere = torch.full((4, 2), _EXPERTS)
    zero_out = quantized(hidden_states, nowhere, weights)
    assert torch.equal(zero_out, torch.zeros(4, 128))
    zero_grad_h, zero_grad_w = torch.autograd.grad(zero_out.sum(), (hidden_states, weights))
    assert torch.equal(zero_grad_h, torch.zeros_like(hidden_states))
    assert torch.equal(zero_grad_w, torch.zeros_like(weights))


@pytest.mark.parametrize("stack", [False, True])
def test_gradients_reach_the_input_and_the_routing_weights(stack):
    quantized, dense = _pair(128, 128, EXPERT_PROJECTION_NAMES[0], stack=stack)
    index, weights = _routing(6, 2)
    gradients = []
    for bank in (quantized, dense):
        hidden_states = torch.randn(6, 128, generator=torch.Generator().manual_seed(3)).requires_grad_()
        routed = weights.clone().requires_grad_()
        bank(hidden_states, index, routed).square().sum().backward()
        gradients.append((hidden_states.grad, routed.grad))
    assert gradients[1][0].abs().max() > 0
    torch.testing.assert_close(gradients[0][0], gradients[1][0], rtol=2e-3, atol=1e-4)
    torch.testing.assert_close(gradients[0][1], gradients[1][1], rtol=2e-3, atol=1e-4)


def test_stacking_keeps_each_experts_storage_bias_and_output():
    names = EXPERT_PROJECTION_NAMES[0]
    buffers = _buffers(96, 40, names, bias=True)
    loaded = Exl3Experts(96, 40, torch.nn.functional.silu, names, buffers)
    stacked = Exl3Experts(96, 40, torch.nn.functional.silu, names, buffers)
    assert stacked.stack_experts() and stacked.stack_experts()
    assert not loaded.is_stacked

    down = stacked.get_submodule(names[2])
    assert torch.equal(down.trellis[3], buffers[3][names[2]]["trellis"])
    assert torch.equal(down.suh[3], buffers[3][names[2]]["suh"]) and down.suh.dtype == torch.float16
    assert torch.equal(down.bias[3], buffers[3][names[2]]["bias"])
    hidden_states = torch.randn(9, 96, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    index, weights = _routing(9, 3)
    expected = loaded(hidden_states, index, weights.double())
    assert expected.abs().max() > 0
    torch.testing.assert_close(stacked(hidden_states, index, weights.double()), expected, rtol=1e-9, atol=1e-9)
    # A bank that dropped its biases would still pass a bias-free reference; this one must differ without them.
    down.bias.zero_()
    assert (stacked(hidden_states, index, weights.double()) - expected).abs().max() > 1e-3


def test_bank_bfloat16_cast_preserves_fp16_scales_and_reuses_backward_hold(monkeypatch):
    quantized, _ = _pair(128, 128, EXPERT_PROJECTION_NAMES[0], stack=True)
    down = quantized.get_submodule("down_proj")
    orig_suh, orig_svh = down.suh.clone(), down.svh.clone()
    quantized.to(dtype=torch.bfloat16)
    assert down.suh.dtype == torch.float16 and torch.equal(down.suh, orig_suh)
    assert down.svh.dtype == torch.float16 and torch.equal(down.svh, orig_svh)

    decodes = []
    orig_rotated = down.rotated_weights
    monkeypatch.setattr(down, "rotated_weights", lambda dtype: decodes.append(dtype) or orig_rotated(dtype))
    hidden_states = torch.randn(4, 128, requires_grad=True)
    index, weights = _routing(4, 2)
    out = quantized(hidden_states, index, weights)
    assert len(decodes) == 1 and BackwardWeightHold.held_bytes > 0
    out.square().sum().backward()
    assert len(decodes) == 1 and BackwardWeightHold.held_bytes == 0


def test_experts_of_differing_bitrates_stay_one_linear_each():
    names = EXPERT_PROJECTION_NAMES[0]
    buffers = _buffers(128, 128, names)
    buffers[2][names[1]] = random_exl3_buffers(128, 128, bitrate=4, seed=99)
    bank = Exl3Experts(128, 128, torch.nn.functional.silu, names, buffers)

    assert not bank.stack_experts() and not bank.is_stacked
    assert len([name for name, _ in bank.named_buffers() if name.endswith(".trellis")]) == 3 * _EXPERTS
    hidden_states = torch.randn(5, 128, generator=torch.Generator().manual_seed(3))
    index, weights = _routing(5, 2)
    assert bank(hidden_states, index, weights).abs().max() > 0
    with pytest.raises(ValueError, match="one shape, bitrate and codebook"):
        Exl3LinearBank([bank.get_submodule(f"{expert_idx}.{names[1]}") for expert_idx in range(_EXPERTS)])


@pytest.mark.parametrize("pad_bias", [False, True])
@pytest.mark.parametrize("stack", [False, True])
def test_gpt_oss_clamped_swiglu_and_biases_match_dense_container(stack, pad_bias):
    hidden, intermediate = 96, 40
    config = GptOssConfig(
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_local_experts=_EXPERTS,
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
    )
    dense = GptOssExperts(config)
    names = ("gate_proj", "up_proj", "down_proj")
    expert_buffers = _buffers(hidden, intermediate, names, bias=True)
    if pad_bias:
        for expert_dict in expert_buffers:
            for proj_buffers in expert_dict.values():
                raw = proj_buffers["bias"]
                padded = torch.zeros(128, dtype=raw.dtype)
                padded[: raw.numel()] = raw
                proj_buffers["bias"] = padded
    quantized = Exl3Experts(
        hidden,
        intermediate,
        None,
        names,
        expert_buffers,
        gate_fn=clamped_swiglu_gate(config.swiglu_alpha, config.swiglu_limit),
    )
    with torch.no_grad():
        for expert_idx in range(_EXPERTS):
            expert = quantized.get_submodule(str(expert_idx))
            for linear in expert.children():
                linear.dense_dtype = torch.float32
            gate, up, down = (expert.get_submodule(name) for name in names)
            dense.gate_up_proj[expert_idx, :, 0::2].copy_(gate.weight.T)
            dense.gate_up_proj[expert_idx, :, 1::2].copy_(up.weight.T)
            dense.down_proj[expert_idx].copy_(down.weight.T)
            dense.gate_up_proj_bias[expert_idx, 0::2].copy_(gate.bias[:intermediate])
            dense.gate_up_proj_bias[expert_idx, 1::2].copy_(up.bias[:intermediate])
            dense.down_proj_bias[expert_idx].copy_(down.bias[:hidden])
    if stack:
        assert quantized.stack_experts()
    # Large input amplitude exercises the clamping at +/-7.0.
    hidden_states = torch.randn(9, hidden, generator=torch.Generator().manual_seed(11)) * 12.0
    index, weights = _routing(9, 2)
    expected = dense(hidden_states, index, weights)
    assert expected.abs().max() > 0
    torch.testing.assert_close(quantized(hidden_states, index, weights), expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("stack", [False, True])
def test_nemotron_gateless_mlp_with_latent_matches_dense_container(stack):
    latent, intermediate = 64, 48
    config = NemotronHConfig(
        hidden_size=128,
        moe_latent_size=latent,
        moe_intermediate_size=intermediate,
        n_routed_experts=_EXPERTS,
        mlp_hidden_act="relu2",
    )
    dense = NemotronHExperts(config)
    names = ("up_proj", "down_proj")
    buffers = [
        {
            "up_proj": random_exl3_buffers(latent, intermediate, seed=2 * expert_idx),
            "down_proj": random_exl3_buffers(intermediate, latent, seed=2 * expert_idx + 1),
        }
        for expert_idx in range(_EXPERTS)
    ]
    quantized = Exl3Experts(latent, intermediate, dense.act_fn, names, buffers)
    with torch.no_grad():
        for expert_idx in range(_EXPERTS):
            expert = quantized.get_submodule(str(expert_idx))
            for linear in expert.children():
                linear.dense_dtype = torch.float32
            dense.up_proj[expert_idx].copy_(expert.get_submodule("up_proj").weight)
            dense.down_proj[expert_idx].copy_(expert.get_submodule("down_proj").weight)
    if stack:
        assert quantized.stack_experts()
    hidden_states = torch.randn(9, latent, generator=torch.Generator().manual_seed(17))
    index, weights = _routing(9, 2)
    expected = dense(hidden_states, index, weights)
    assert expected.abs().max() > 0
    torch.testing.assert_close(quantized(hidden_states, index, weights), expected, rtol=1e-3, atol=1e-4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
