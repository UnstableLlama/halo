#!/usr/bin/env python
"""``Exl3Linear`` against the dense linear its storage decodes to: the forward, the input gradient, the padding of
either side, and what the autograd graph and a PEFT wrap keep of it."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.autograd.graph import save_on_cpu
from torch.utils.checkpoint import checkpoint

from halo.kernels.exl3 import linear as exl3_linear
from halo.kernels.exl3.linear import BackwardWeightHold, Exl3Linear, rotate_blocks
from tests.common.exl3_checkpoints import random_exl3_buffers


@pytest.fixture(autouse=True)
def _check_hold_clean():
    assert BackwardWeightHold.held_bytes == 0
    yield
    assert BackwardWeightHold.held_bytes == 0


def _linear(in_features, out_features, **kwargs) -> Exl3Linear:
    linear = Exl3Linear(in_features, out_features, random_exl3_buffers(in_features, out_features, **kwargs))
    linear.dense_dtype = torch.float64
    return linear


def _dense_reference(linear: Exl3Linear, x: torch.Tensor) -> torch.Tensor:
    return F.linear(x, linear.weight, None if linear.bias is None else linear.bias[: linear.out_features].double())


@pytest.mark.parametrize(
    ("in_features", "out_features", "bias"), [(128, 256, False), (256, 128, True), (250, 380, True), (64, 100, False)]
)
@pytest.mark.parametrize("codebook", ["3inst", "mcg", "mul1"])
def test_forward_and_input_gradient_match_the_dense_linear(in_features, out_features, bias, codebook):
    linear = _linear(in_features, out_features, bias=bias, codebook=codebook)
    x = torch.randn(3, 5, in_features, dtype=torch.float64, requires_grad=True)

    got, expected = linear(x), _dense_reference(linear, x)
    assert got.shape == (3, 5, out_features)
    torch.testing.assert_close(got, expected, rtol=1e-9, atol=1e-9)
    probe = torch.randn_like(expected)
    torch.testing.assert_close(
        torch.autograd.grad((got * probe).sum(), x)[0],
        torch.autograd.grad((expected * probe).sum(), x)[0],
        rtol=1e-9,
        atol=1e-9,
    )


def test_rotating_in_row_chunks_matches_one_pass(monkeypatch):
    linear = _linear(250, 380, bias=True)
    x = torch.randn(3, 5, 250, dtype=torch.float64, requires_grad=True)

    def forward_and_gradient():
        y = linear(x)
        return y.detach(), torch.autograd.grad(y.square().sum(), x)[0]

    whole = (*forward_and_gradient(), linear.weight)
    # Two rows per pass on the 256-wide input side, one on the 384-wide output side: 15 rows take 8 and 15 passes.
    # The dense weight takes two bands of 128 input rows, the second holding the six padded ones.
    monkeypatch.setattr(exl3_linear, "ROTATION_CHUNK_ELEMENTS", 512)
    chunked = (*forward_and_gradient(), linear.weight)
    assert chunked[2].shape == (380, 250)
    # A matmul's summation order follows its batch shape, so the passes agree to rounding, not bit for bit.
    for got, expected in zip(chunked, whole, strict=True):
        torch.testing.assert_close(got, expected, rtol=1e-12, atol=1e-12)


def test_rotate_blocks_refuses_unaligned_width():
    with pytest.raises(ValueError, match="divisible by 128"):
        rotate_blocks(torch.zeros(2, 130))


def test_the_dense_weight_is_the_storage_formula():
    """``diag(suh) · H · decode(trellis) · H · diag(svh)``, built here with an explicit block-diagonal Hadamard."""
    linear = _linear(256, 128)
    block = torch.ones(1, 1, dtype=torch.float64)
    for _ in range(7):
        block = torch.cat([torch.cat([block, block], 1), torch.cat([block, -block], 1)], 0)
    block = block / 128**0.5
    effective = (
        torch.diag(linear.suh.double())
        @ torch.block_diag(block, block)
        @ linear.rotated_weight(torch.float64)
        @ block
        @ torch.diag(linear.svh.double())
    )
    torch.testing.assert_close(linear.weight, effective.T, rtol=1e-10, atol=1e-10)


def test_packed_signs_of_an_early_conversion_decode_least_significant_bit_first():
    buffers = random_exl3_buffers(128, 128)
    signs_in, signs_out = (torch.randint(0, 2, (128,)) for _ in range(2))
    weights = 1 << torch.arange(16)
    for name, packed, signs in (("suh", "su", signs_in), ("svh", "sv", signs_out)):
        del buffers[name]
        buffers[packed] = (signs.view(-1, 16) * weights).sum(-1).to(torch.int32).to(torch.int16)
    packed_linear = Exl3Linear(128, 128, buffers)
    reference = Exl3Linear(
        128,
        128,
        {
            "trellis": buffers["trellis"],
            "mcg": buffers["mcg"],
            "suh": (1 - 2 * signs_in).half(),
            "svh": (1 - 2 * signs_out).half(),
        },
    )
    x = torch.randn(2, 128, dtype=torch.float64)
    torch.testing.assert_close(packed_linear(x), reference(x))


def test_bfloat16_cast_preserves_fp16_scales():
    linear = _linear(128, 128, bias=True)
    orig_suh, orig_svh = linear.suh.clone(), linear.svh.clone()
    linear.to(dtype=torch.bfloat16)
    assert linear.suh.dtype == torch.float16 and torch.equal(linear.suh, orig_suh)
    assert linear.svh.dtype == torch.float16 and torch.equal(linear.svh, orig_svh)


def _counted_decodes(linear, monkeypatch) -> list:
    decodes = []
    rotated_weight = linear.rotated_weight
    monkeypatch.setattr(linear, "rotated_weight", lambda dtype: decodes.append(dtype) or rotated_weight(dtype))
    return decodes


def test_backward_decodes_again_when_the_hold_has_no_room(monkeypatch):
    linear = _linear(256, 384)
    decodes = _counted_decodes(linear, monkeypatch)
    # One byte short of the 256 x 384 float64 weight.
    monkeypatch.setattr(exl3_linear, "BACKWARD_WEIGHT_BYTES", 256 * 384 * 8 - 1)
    x = torch.randn(2, 256, dtype=torch.float64, requires_grad=True)

    y = linear(x)
    assert len(decodes) == 1 and BackwardWeightHold.held_bytes == 0
    saved = [
        tensor
        for node in _graph_nodes(y.grad_fn)
        for name in dir(node)
        if name.startswith("_saved_") and isinstance(tensor := getattr(node, name), torch.Tensor)
    ] + [tensor for node in _graph_nodes(y.grad_fn) for tensor in getattr(node, "saved_tensors", ())]
    # The shared 128-wide rotation is the largest storage the graph may hold; the weight is six times that.
    assert saved and all(tensor.untyped_storage().nbytes() <= 128 * 128 * 8 for tensor in saved)
    y.sum().backward()
    assert len(decodes) == 2


def test_save_on_cpu_over_stand_in_still_computes_exact_gradients(monkeypatch):
    """Under ``save_on_cpu()`` / saved-tensor hooks, a 0-stride stand-in may be copied contiguous; ``ctx.weight_held``
    must still force a re-decode rather than multiplying by contiguous zeros."""
    linear = _linear(256, 384)
    x = torch.randn(2, 256, dtype=torch.float64, requires_grad=True)
    probe = torch.randn(2, 384, dtype=torch.float64)
    (expected,) = torch.autograd.grad((_dense_reference(linear, x) * probe).sum(), x)
    assert expected.abs().max() > 0

    monkeypatch.setattr(exl3_linear, "BACKWARD_WEIGHT_BYTES", 0)
    with save_on_cpu():
        y = linear(x)
    (got,) = torch.autograd.grad((y * probe).sum(), x)
    torch.testing.assert_close(got, expected, rtol=1e-9, atol=1e-9)


def test_backward_reuses_the_held_decode_and_releases_it(monkeypatch):
    linear = _linear(256, 384)
    x = torch.randn(2, 256, dtype=torch.float64, requires_grad=True)
    probe = torch.randn(2, 384, dtype=torch.float64)
    monkeypatch.setattr(exl3_linear, "BACKWARD_WEIGHT_BYTES", 0)
    (decoded_again,) = torch.autograd.grad((linear(x) * probe).sum(), x)
    monkeypatch.setattr(exl3_linear, "BACKWARD_WEIGHT_BYTES", 256 * 384 * 8)
    decodes = _counted_decodes(linear, monkeypatch)

    y = linear(x)
    assert BackwardWeightHold.held_bytes == 256 * 384 * 8
    # The budget is full, so a second live graph holds nothing.
    second = linear(x)
    assert BackwardWeightHold.held_bytes == 256 * 384 * 8
    (held,) = torch.autograd.grad((y * probe).sum(), x)
    del y
    assert len(decodes) == 2 and BackwardWeightHold.held_bytes == 0
    assert torch.equal(held, decoded_again)
    (unheld,) = torch.autograd.grad((second * probe).sum(), x)
    assert len(decodes) == 3 and torch.equal(unheld, decoded_again)


def test_a_checkpointed_block_decodes_twice_and_holds_only_while_recomputed(monkeypatch):
    linear = _linear(256, 384)
    decodes = _counted_decodes(linear, monkeypatch)
    x = torch.randn(2, 256, dtype=torch.float64, requires_grad=True)
    (reference,) = torch.autograd.grad(linear(x).square().sum(), x)
    decodes.clear()

    y = checkpoint(lambda hidden: linear(hidden).square(), x, use_reentrant=False)
    assert len(decodes) == 1 and BackwardWeightHold.held_bytes == 0
    (got,) = torch.autograd.grad(y.sum(), x)
    assert len(decodes) == 2 and BackwardWeightHold.held_bytes == 0
    assert torch.equal(got, reference)


def test_a_checkpointed_block_past_the_budget_still_recomputes(monkeypatch):
    linear = _linear(256, 384)
    x = torch.randn(2, 256, dtype=torch.float64, requires_grad=True)
    (reference,) = torch.autograd.grad(linear(x).square().sum(), x)
    # Room for one of the block's two weights: the second forward saves its placeholder in both passes.
    monkeypatch.setattr(exl3_linear, "BACKWARD_WEIGHT_BYTES", 256 * 384 * 8)
    decodes = _counted_decodes(linear, monkeypatch)

    y = checkpoint(lambda hidden: linear(hidden).square() + linear(hidden).square(), x, use_reentrant=False)
    (got,) = torch.autograd.grad(y.sum(), x)
    assert len(decodes) == 5 and BackwardWeightHold.held_bytes == 0
    torch.testing.assert_close(got, 2 * reference, rtol=1e-12, atol=1e-12)


def test_a_graph_dropped_without_a_backward_returns_its_hold():
    linear = _linear(256, 384)
    y = linear(torch.randn(2, 256, dtype=torch.float64, requires_grad=True))
    assert BackwardWeightHold.held_bytes == 256 * 384 * 8
    del y
    assert BackwardWeightHold.held_bytes == 0


def test_a_forward_with_no_gradient_to_return_holds_nothing():
    linear = _linear(256, 384)
    y = linear(torch.randn(2, 256, dtype=torch.float64))
    assert not y.requires_grad and BackwardWeightHold.held_bytes == 0


def _graph_nodes(root):
    seen, stack = [], [root]
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.append(node)
        stack.extend(parent for parent, _ in node.next_functions)
    return seen


def test_it_holds_no_parameter_and_its_storage_round_trips():
    linear = _linear(128, 256, bias=True, codebook="mul1", bitrate=2.5)
    assert isinstance(linear, nn.Linear)
    assert list(linear.parameters()) == []
    assert sorted(linear.state_dict()) == ["bias", "mul1", "suh", "svh", "trellis"]
    assert (linear.bits_per_weight, linear.codebook) == (2.5, "mul1")
    with pytest.raises(AttributeError):
        linear.weight = torch.zeros(256, 128)


@pytest.mark.parametrize(
    ("in_features", "out_features", "drop", "message"),
    [
        (128, 128, "trellis", "needs its trellis"),
        (128, 128, "suh", "'suh' scale vector"),
        (100, 300, None, "not this layer's"),
        (129, 128, None, "not this layer's"),
        (0, 128, None, "positive dimensions"),
    ],
)
def test_storage_that_is_not_the_layers_is_refused(in_features, out_features, drop, message):
    buffers = random_exl3_buffers(128, 128)
    if drop:
        del buffers[drop]
    with pytest.raises(ValueError, match=message):
        Exl3Linear(in_features, out_features, buffers)
    with pytest.raises(ValueError, match="Unknown EXL3 tensors"):
        Exl3Linear(128, 128, {**random_exl3_buffers(128, 128), "scale": torch.ones(1)})


def test_stock_peft_lora_trains_over_the_frozen_base():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(1))
            self.q_proj = _linear(128, 256)
            self.q_proj.dense_dtype = torch.float32

        def forward(self, x):
            return self.q_proj(x)

    model = get_peft_model(Block(), LoraConfig(r=4, target_modules=["q_proj"], init_lora_weights=False))
    base = model.base_model.model.q_proj.base_layer
    x = torch.randn(2, 128)

    model(x).square().sum().backward()
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert sorted(name.rsplit(".", 3)[1] for name in trainable) == ["lora_A", "lora_B"]
    assert all(parameter.grad.abs().sum() > 0 and parameter.dtype == torch.float32 for parameter in trainable.values())
    delta = model.base_model.model.q_proj.get_delta_weight("default")
    torch.testing.assert_close(model(x), F.linear(x, base.weight + delta), rtol=1e-4, atol=1e-4)


def test_placing_an_adapter_reads_the_device_off_the_trellis(monkeypatch):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(1))
            self.q_proj = _linear(128, 256)

    decodes = []
    rotated_weight = Exl3Linear.rotated_weight
    monkeypatch.setattr(
        Exl3Linear, "rotated_weight", lambda self, *args: decodes.append(self) or rotated_weight(self, *args)
    )
    get_peft_model(Block(), LoraConfig(r=4, target_modules=["q_proj"]))
    # PEFT still reads `weight` for the layer's shape, dtype and torchao dispatch (two reads when torchao is
    # installed, one otherwise); without `qweight` its module placement adds two reads per submodule of the new layer.
    assert len(decodes) <= 4


def test_block_padded_bias_trims_to_out_features_and_wrong_bias_width_raises():
    buffers = random_exl3_buffers(250, 200, bias=True)
    padded_bias = torch.full((256,), 99.0, dtype=buffers["bias"].dtype)
    padded_bias[:200] = buffers["bias"]
    buffers["bias"] = padded_bias
    linear = Exl3Linear(250, 200, buffers)
    linear.dense_dtype = torch.float64
    x = torch.randn(2, 4, 250, dtype=torch.float64, requires_grad=True)

    got, expected = linear(x), _dense_reference(linear, x)
    assert got.shape == (2, 4, 200)
    torch.testing.assert_close(got, expected, rtol=1e-9, atol=1e-9)

    bad_buffers = {**random_exl3_buffers(128, 200), "bias": torch.zeros(201, dtype=torch.float16)}
    with pytest.raises(ValueError, match="The bias .* does not match out_features 200"):
        Exl3Linear(128, 200, bad_buffers)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
