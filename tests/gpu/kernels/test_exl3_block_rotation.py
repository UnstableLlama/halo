#!/usr/bin/env python
"""The Triton block Hadamard rotation (plain and fused-scale) of an EXL3 linear against an fp64 matmul with the
Sylvester matrix: forward no worse than the fp32 matmul it replaces, the gradient, a wrong-order control, a whole
``Exl3Linear`` on CUDA against its CPU fp64 self, and the kernel's compile count after its warm-up."""

import torch

from halo.kernels.exl3 import linear as exl3_linear
from halo.kernels.exl3.linear import (
    ROTATION_BLOCK,
    ROTATION_KERNEL_DTYPES,
    Exl3Linear,
    rotate_blocks_with_scale,
    warm_block_rotation,
)
from tests.common.exl3_checkpoints import random_exl3_buffers
from tests.common.harness import gpu_test_main, record_check

# Rows and width: one block, a ragged batch, a row count past a multiple of the kernel's row tile, a wide row.
SHAPES = ((1, 128), (3, 5, 256), (2049, 384), (7, 4096))
# The kernel may miss fp64 by this much more than the fp32 matmul form does at the same dtype.
MATMUL_ERROR_RATIO = 1.5
# What a rotation with two outputs swapped must miss fp64 by, against the kernel's own error.
CONTROL_MARGIN = 10.0
LAYER_TOLERANCE = 1e-4


def _fp64_rotation(x: torch.Tensor) -> torch.Tensor:
    block = torch.ones(1, 1, dtype=torch.float64, device=x.device)
    while block.shape[0] < ROTATION_BLOCK:
        block = torch.cat([torch.cat([block, block], 1), torch.cat([block, -block], 1)], 0)
    return (x.double().unflatten(-1, (-1, ROTATION_BLOCK)) @ (block / ROTATION_BLOCK**0.5)).flatten(-2)


def _matmul_form(x: torch.Tensor) -> torch.Tensor:
    rotation = exl3_linear._rotation(x.device, torch.float32)
    return (x.float().unflatten(-1, (-1, ROTATION_BLOCK)) @ rotation).flatten(-2).to(x.dtype)


def _worst(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    return (candidate.double() - reference).abs().max().item()


def test_forward_matches_fp64_no_worse_than_the_matmul(dtype):
    for shape in SHAPES:
        x = torch.randn(*shape, device="cuda", dtype=dtype, generator=torch.Generator("cuda").manual_seed(sum(shape)))
        reference = _fp64_rotation(x)
        kernel = exl3_linear.rotate_blocks(x)
        assert kernel.dtype == dtype and kernel.shape == x.shape
        kernel_error, matmul_error = _worst(kernel, reference), _worst(_matmul_form(x), reference)
        assert kernel_error <= MATMUL_ERROR_RATIO * matmul_error, f"{shape}: {kernel_error:.2e} vs {matmul_error:.2e}"


def test_the_kernel_path_is_the_one_measured():
    x = torch.randn(2, ROTATION_BLOCK, device="cuda", requires_grad=True)
    assert type(exl3_linear.rotate_blocks(x).grad_fn).__name__ == "_BlockRotationBackward"


def test_gradient_is_the_rotation_of_the_cotangent():
    for shape in SHAPES:
        x = torch.randn(*shape, device="cuda", requires_grad=True)
        cotangent = torch.randn(*shape, device="cuda")
        (gradient,) = torch.autograd.grad(exl3_linear.rotate_blocks(x), x, cotangent)
        assert _worst(gradient, _fp64_rotation(cotangent)) < 1e-5, shape


def test_swapped_outputs_fail_the_comparison():
    x = torch.randn(4, 2 * ROTATION_BLOCK, device="cuda")
    reference = _fp64_rotation(x)
    kernel = exl3_linear.rotate_blocks(x)
    swapped = kernel.clone()
    swapped[:, [1, 2]] = kernel[:, [2, 1]]
    assert _worst(swapped, reference) > CONTROL_MARGIN * _worst(kernel, reference)


def test_a_cuda_layer_matches_its_cpu_fp64_forward_and_gradient():
    linear = Exl3Linear(250, 380, random_exl3_buffers(250, 380, bias=True))
    x = torch.randn(3, 5, 250, dtype=torch.float64, requires_grad=True)
    expected = linear(x)
    (expected_gradient,) = torch.autograd.grad(expected.square().sum(), x)
    on_cuda = linear.cuda()
    x_cuda = x.detach().float().cuda().requires_grad_()
    got = on_cuda(x_cuda)
    (gradient,) = torch.autograd.grad(got.square().sum(), x_cuda)
    scale = expected.abs().max().item()
    assert _worst(got.cpu(), expected.detach()) < LAYER_TOLERANCE * scale
    assert _worst(gradient.cpu(), expected_gradient) < LAYER_TOLERANCE * expected_gradient.abs().max().item()


def test_fused_per_expert_scaled_rotation_matches_cpu_fp64():
    experts, rows, in_w, padded_w, out_w = 4, 19, 200, 256, 180
    gen = torch.Generator().manual_seed(5)
    x_cpu = torch.randn(rows, in_w, dtype=torch.float64, generator=gen).requires_grad_()
    scale_cpu = torch.randn(experts, padded_w, generator=gen).half()
    expert_cpu = torch.randint(0, experts, (rows,), generator=gen)

    ref_in = rotate_blocks_with_scale(
        x_cpu, scale_cpu, expert=expert_cpu, padded_width=padded_w, out_width=padded_w, scale_before=True
    )
    ref_out = rotate_blocks_with_scale(
        ref_in, scale_cpu, expert=expert_cpu, padded_width=padded_w, out_width=out_w, scale_before=False
    )
    (ref_grad,) = torch.autograd.grad(ref_out.square().sum(), x_cpu)

    x_cuda = x_cpu.detach().float().cuda().requires_grad_()
    scale_cuda = scale_cpu.cuda()
    expert_cuda = expert_cpu.cuda()
    got_in = rotate_blocks_with_scale(
        x_cuda, scale_cuda, expert=expert_cuda, padded_width=padded_w, out_width=padded_w, scale_before=True
    )
    got_out = rotate_blocks_with_scale(
        got_in, scale_cuda, expert=expert_cuda, padded_width=padded_w, out_width=out_w, scale_before=False
    )
    (got_grad,) = torch.autograd.grad(got_out.square().sum(), x_cuda)
    assert _worst(got_out.cpu(), ref_out.detach()) < LAYER_TOLERANCE * ref_out.abs().max().item()
    assert _worst(got_grad.cpu(), ref_grad) < LAYER_TOLERANCE * ref_grad.abs().max().item()


def _compiled_binaries() -> int:
    caches = exl3_linear._rotate_kernel.device_caches
    device = torch.cuda.current_device()
    return len(caches[device][0]) if device in caches else 0


def test_no_compile_after_the_warm_up_for_any_shape():
    exl3_linear._rotate_kernel.device_caches.clear()
    warm_block_rotation(torch.device("cuda", torch.cuda.current_device()), with_expert_banks=True)
    warm = _compiled_binaries()
    # Plain + 1-D scale (before/after) + 2-D per-expert scale (before/after) = 5 variants per dtype.
    assert warm == 5 * len(ROTATION_KERNEL_DTYPES), f"the warm-up compiled {warm} binaries"
    for dtype in ROTATION_KERNEL_DTYPES:
        # Triton specializes an integer argument on divisibility by 16: 16 and 4096 rows sit beside the odd counts.
        for shape in (*SHAPES, (16, 128), (4096, 256), (1, 2048)):
            x = torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=True)
            torch.autograd.grad(exl3_linear.rotate_blocks(x).float().sum(), x)
            scale_1d = torch.ones(shape[-1], device="cuda", dtype=torch.float16)
            scale_2d = torch.ones(2, shape[-1], device="cuda", dtype=torch.float16)
            expert = torch.zeros(x.numel() // shape[-1], device="cuda", dtype=torch.int64)
            y1 = rotate_blocks_with_scale(x, scale_1d, padded_width=shape[-1], out_width=shape[-1], scale_before=True)
            torch.autograd.grad(y1.float().sum(), x)
            y2 = rotate_blocks_with_scale(
                x, scale_2d, expert=expert, padded_width=shape[-1], out_width=shape[-1], scale_before=False
            )
            torch.autograd.grad(y2.float().sum(), x)
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"


@gpu_test_main(exact_world_size=1, prefix="exl3_block_rotation", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype in ROTATION_KERNEL_DTYPES:
        record_check(
            checks,
            f"matches_fp64[{dtype}]",
            lambda d=dtype: test_forward_matches_fp64_no_worse_than_the_matmul(d),
        )
    record_check(checks, "kernel_path", test_the_kernel_path_is_the_one_measured)
    record_check(checks, "gradient", test_gradient_is_the_rotation_of_the_cotangent)
    record_check(checks, "negative_control", test_swapped_outputs_fail_the_comparison)
    record_check(checks, "layer_matches_cpu_fp64", test_a_cuda_layer_matches_its_cpu_fp64_forward_and_gradient)
    record_check(checks, "fused_expert_scale_matches_fp64", test_fused_per_expert_scaled_rotation_matches_cpu_fp64)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_shape)
    return {"checks": checks}


if __name__ == "__main__":
    run()
