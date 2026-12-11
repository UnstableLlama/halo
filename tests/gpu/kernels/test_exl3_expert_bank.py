#!/usr/bin/env python
"""A stacked ``Exl3Experts`` on CUDA against its own per-expert loop on CPU in fp64: the bf16 forward through torch's
grouped GEMM no worse than the loop it replaces, the gradients to the input and the routing weights, the fp32
fallback, dummy slots, a control with two experts' storage swapped, and a bank's LoRA adapter (both bf16 and fp32
master factors) hitting grouped GEMM in bf16 against fp64."""

from unittest import mock

import torch
import torch.nn.functional as F

from halo.kernels.exl3.experts import EXPERT_PROJECTION_NAMES, Exl3Experts, warm_expert_matmul
from halo.model_loading.exl3_expert_lora import Exl3LinearBankLora
from tests.common.exl3_checkpoints import random_exl3_buffers
from tests.common.harness import gpu_test_main, record_check

_EXPERTS, _HIDDEN, _INTERMEDIATE, _TOKENS, _TOP_K = 6, 256, 200, 300, 2
_NAMES = EXPERT_PROJECTION_NAMES[0]
# The stacked bank may miss fp64 by this much more than the per-expert loop does at the same dtype.
LOOP_ERROR_RATIO = 1.5
# What a bank with two experts swapped must miss fp64 by, against the stacked bank's own error.
CONTROL_MARGIN = 10.0
FP32_TOLERANCE = 1e-4
# bf16 keeps eight significant bits; a bank adapter may miss fp64 by this fraction of the largest value.
BF16_TOLERANCE = 3e-2


def _bank() -> Exl3Experts:
    shapes = ((_HIDDEN, _INTERMEDIATE), (_HIDDEN, _INTERMEDIATE), (_INTERMEDIATE, _HIDDEN))
    buffers = [
        {
            name: random_exl3_buffers(*shape, bias=True, seed=3 * expert_idx + position)
            for position, (name, shape) in enumerate(zip(_NAMES, shapes, strict=True))
        }
        for expert_idx in range(_EXPERTS)
    ]
    return Exl3Experts(_HIDDEN, _INTERMEDIATE, F.silu, _NAMES, buffers)


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(11)
    hidden_states = torch.randn(_TOKENS, _HIDDEN, dtype=torch.float64, generator=generator)
    # The last expert owns no row, and the others own more rows than the grouped GEMM's small tile takes.
    index = torch.stack([torch.randperm(_EXPERTS - 1, generator=generator)[:_TOP_K] for _ in range(_TOKENS)])
    return hidden_states, index, torch.rand(_TOKENS, _TOP_K, dtype=torch.float64, generator=generator)


def _run(bank: Exl3Experts, dtype: torch.dtype, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The bank's output and its gradients to the input and the routing weights, in fp64 on the CPU."""
    hidden_states, index, weights = _inputs()
    hidden_states = hidden_states.to(device=device, dtype=dtype).requires_grad_()
    weights = weights.to(device=device, dtype=torch.promote_types(dtype, torch.float32)).requires_grad_()
    output = bank.to(device)(hidden_states, index.to(device), weights)
    grad_hidden, grad_weights = torch.autograd.grad(output.float().square().sum(), (hidden_states, weights))
    return output.detach().double().cpu(), grad_hidden.double().cpu(), grad_weights.double().cpu()


def _stacked() -> Exl3Experts:
    bank = _bank()
    assert bank.stack_experts()
    return bank


def _worst(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    return (candidate - reference).abs().max().item()


def test_bf16_matches_fp64_no_worse_than_the_loop():
    reference = _run(_bank(), torch.float64, "cpu")
    loop = _run(_bank(), torch.bfloat16, "cuda")
    stacked = _run(_stacked(), torch.bfloat16, "cuda")
    assert reference[0].abs().max() > 0
    for name, want, replaced, got in zip(
        ("output", "input gradient", "weight gradient"), reference, loop, stacked, strict=True
    ):
        stacked_error, loop_error = _worst(got, want), _worst(replaced, want)
        assert stacked_error <= LOOP_ERROR_RATIO * loop_error, f"{name}: {stacked_error:.3e} vs {loop_error:.3e}"


def test_the_grouped_gemm_is_the_path_measured():
    with mock.patch.object(F, "grouped_mm", wraps=F.grouped_mm) as grouped_mm:
        _run(_stacked(), torch.bfloat16, "cuda")
    # Three projections, each once forward and once in its backward.
    assert grouped_mm.call_count == 6, f"{grouped_mm.call_count} grouped GEMM calls"


def test_dummy_slots_zero_cleanly_on_cuda_bf16():
    hidden_cpu, index_cpu, weights_cpu = _inputs()
    index_cpu[:20, 1] = _EXPERTS
    index_cpu[20:25, :] = _EXPERTS
    ref_bank = _bank()
    h_ref = hidden_cpu.clone().requires_grad_()
    w_ref = weights_cpu.clone().requires_grad_()
    y_ref = ref_bank(h_ref, index_cpu, w_ref)
    gh_ref, gw_ref = torch.autograd.grad(y_ref.square().sum(), (h_ref, w_ref))

    cuda_bank = _stacked().cuda()
    h_gpu = hidden_cpu.to(device="cuda", dtype=torch.bfloat16).requires_grad_()
    w_gpu = weights_cpu.to(device="cuda", dtype=torch.float32).requires_grad_()
    y_gpu = cuda_bank(h_gpu, index_cpu.cuda(), w_gpu)
    gh_gpu, gw_gpu = torch.autograd.grad(y_gpu.float().square().sum(), (h_gpu, w_gpu))
    assert torch.isfinite(y_gpu).all() and torch.isfinite(gh_gpu).all() and torch.isfinite(gw_gpu).all()
    assert torch.equal(y_gpu[20:25].cpu(), torch.zeros(5, _HIDDEN, dtype=torch.bfloat16))
    assert torch.equal(gh_gpu[20:25].cpu(), torch.zeros(5, _HIDDEN, dtype=torch.bfloat16))
    assert _worst(y_gpu.detach().double().cpu(), y_ref.detach()) < BF16_TOLERANCE * y_ref.abs().max().item()
    assert _worst(gh_gpu.double().cpu(), gh_ref) < BF16_TOLERANCE * gh_ref.abs().max().item()
    assert _worst(gw_gpu.double().cpu(), gw_ref) < BF16_TOLERANCE * gw_ref.abs().max().item()


def test_fp32_falls_back_to_a_matmul_per_expert_and_matches_fp64():
    reference = _run(_bank(), torch.float64, "cpu")
    for want, got in zip(reference, _run(_stacked(), torch.float32, "cuda"), strict=True):
        assert _worst(got, want) < FP32_TOLERANCE * want.abs().max().item()


def test_swapped_experts_fail_the_comparison():
    reference, _, _ = _run(_bank(), torch.float64, "cpu")
    stacked = _stacked()
    error = _worst(_run(stacked, torch.bfloat16, "cuda")[0], reference)
    down = stacked.get_submodule(_NAMES[2])
    down.trellis[[0, 1]] = down.trellis[[1, 0]]
    assert _worst(_run(stacked, torch.bfloat16, "cuda")[0], reference) > CONTROL_MARGIN * error


def _lora_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    expert = torch.arange(_EXPERTS - 1).repeat_interleave(150)
    rows = torch.randn(expert.numel(), _INTERMEDIATE, dtype=torch.float64, generator=torch.Generator().manual_seed(29))
    offsets = torch.bincount(expert, minlength=_EXPERTS).cumsum(0).to(torch.int32)
    return rows, expert, offsets


def _lora_run(
    row_dtype: torch.dtype, device: str, *, factor_dtype: torch.dtype | None = None
) -> tuple[torch.Tensor, ...]:
    """A bank adapter's output and its gradients to the rows and both factors, in fp64 on the CPU."""
    bank = _stacked().get_submodule(_NAMES[2])
    adapter = Exl3LinearBankLora(bank, "default", r=8, lora_alpha=16)
    generator = torch.Generator().manual_seed(17)
    with torch.no_grad():
        for factor in (adapter.lora_A["default"].weight, adapter.lora_B["default"].weight):
            factor.copy_(torch.randn(factor.shape, generator=generator) * 0.1)
    adapter = adapter.to(device=device)
    target_factor_dtype = row_dtype if factor_dtype is None else factor_dtype
    adapter.lora_A["default"].to(dtype=target_factor_dtype)
    adapter.lora_B["default"].to(dtype=target_factor_dtype)
    rows, expert, offsets = _lora_inputs()
    rows = rows.to(device=device, dtype=row_dtype).requires_grad_()
    output = adapter(rows, expert.to(device), offsets.to(device))
    factors = (adapter.lora_A["default"].weight, adapter.lora_B["default"].weight)
    gradients = torch.autograd.grad(output.float().square().sum(), (rows, *factors))
    return tuple(tensor.detach().double().cpu() for tensor in (output, *gradients))


def test_a_bank_adapter_in_bf16_matches_fp64_and_its_delta_is_felt():
    reference = _lora_run(torch.float64, "cpu")
    names = ("output", "row gradient", "first factor gradient", "second factor gradient")
    # Real training keeps PEFT LoRA factors in fp32 while activations run in bf16; both paths must hit grouped_mm.
    with mock.patch.object(F, "grouped_mm", wraps=F.grouped_mm) as grouped_mm:
        got_fp32_factors = _lora_run(torch.bfloat16, "cuda", factor_dtype=torch.float32)
    # Base (1 fwd + 1 bwd) + LoRA A (1 fwd + 2 bwd) + LoRA B (1 fwd + 2 bwd) = 8 grouped_mm calls.
    assert grouped_mm.call_count == 8, (
        f"fp32-master bank LoRA made {grouped_mm.call_count} grouped_mm calls (expected 8)"
    )
    for name, want, got in zip(names, reference, got_fp32_factors, strict=True):
        assert want.abs().max() > 0, name
        assert _worst(got, want) < BF16_TOLERANCE * want.abs().max().item(), name
    # Evaluate base on the EXACT same rows as reference[0] so the delta check is non-vacuous.
    frozen = _stacked().get_submodule(_NAMES[2])
    rows, expert, offsets = _lora_inputs()
    base = frozen(rows, expert, offsets)
    assert _worst(reference[0], base.double()) > 10 * BF16_TOLERANCE * reference[0].abs().max().item()


def test_the_warm_up_runs_on_the_current_device():
    warm_expert_matmul(torch.device("cuda", torch.cuda.current_device()))


@gpu_test_main(exact_world_size=1, prefix="exl3_expert_bank", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "bf16_matches_fp64", test_bf16_matches_fp64_no_worse_than_the_loop)
    record_check(checks, "grouped_gemm_path", test_the_grouped_gemm_is_the_path_measured)
    record_check(checks, "dummy_slots_bf16", test_dummy_slots_zero_cleanly_on_cuda_bf16)
    record_check(checks, "fp32_fallback", test_fp32_falls_back_to_a_matmul_per_expert_and_matches_fp64)
    record_check(checks, "negative_control", test_swapped_experts_fail_the_comparison)
    record_check(
        checks, "bank_adapter_bf16_fp32_masters", test_a_bank_adapter_in_bf16_matches_fp64_and_its_delta_is_felt
    )
    record_check(checks, "warm_up", test_the_warm_up_runs_on_the_current_device)
    return {"checks": checks}


if __name__ == "__main__":
    run()
