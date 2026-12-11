#!/usr/bin/env python
"""The Triton EXL3 trellis decode against the PyTorch decode, bit for bit, over every bitrate, codebook and dtype,
all 65,536 states of each codebook, a row slice, a deliberately wrong plan, and the kernel's compile count after its
warm-up."""

import torch

from halo.kernels.exl3 import trellis
from halo.kernels.exl3.trellis import TILE_SIDE, decode_trellis, warm_trellis_decode
from tests.common.harness import gpu_test_main, record_check

HALF_RATE_WORDS = (24, 40, 56)
WORDS_PER_TILE = tuple(TILE_SIDE * bits for bits in range(1, 9)) + HALF_RATE_WORDS
# Tiles in and out: square, a width off the kernel block, a single column, and one past a block of 1024 weights.
TILE_SHAPES = ((8, 8), (3, 21), (16, 1), (2, 65))
DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _random_trellis(tiles: tuple[int, int], words: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-(1 << 15), 1 << 15, (*tiles, words), dtype=torch.int16, generator=generator).cuda()


def _cases():
    for words in WORDS_PER_TILE:
        for codebook in ("mul1",) if words in HALF_RATE_WORDS else ("mul1", "mcg", "3inst"):
            for tiles in TILE_SHAPES:
                yield _random_trellis(tiles, words, seed=words + tiles[1]), codebook


def test_kernel_matches_the_torch_decode_bitwise():
    for packed, codebook in _cases():
        for dtype in DTYPES:
            kernel = decode_trellis(packed, codebook, dtype)
            reference = trellis._decode_in_torch(packed, codebook, dtype)
            assert kernel.dtype == reference.dtype == dtype and kernel.shape == reference.shape
            assert torch.equal(kernel, reference), (
                f"{tuple(packed.shape)} {codebook} {dtype}: {(kernel != reference).sum().item()} of {kernel.numel()}"
            )


def test_all_65536_codebook_states_match_bitwise():
    # At 8 bpw each tile holds 128 int16 words (256 bytes = 256 weights); 512 tiles hold 65,536 int16 words so every
    # 16-bit codebook state 0..65535 appears verbatim at a window boundary.
    states = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16)
    packed = states.view(32, 16, 128).cuda()
    for codebook in ("3inst", "mcg", "mul1"):
        for dtype in (torch.float16, torch.bfloat16):
            kernel = decode_trellis(packed, codebook, dtype)
            reference = trellis._decode_in_torch(packed, codebook, dtype)
            assert torch.equal(kernel, reference), f"all-states {codebook} {dtype}"


def test_a_row_slice_decodes_as_its_rows_of_the_whole():
    packed = _random_trellis((24, 9), 48, seed=7)
    whole = trellis._decode_in_torch(packed, "mul1", torch.bfloat16)
    assert torch.equal(decode_trellis(packed[8:16], "mul1", torch.bfloat16), whole[8 * TILE_SIDE : 16 * TILE_SIDE])


def test_a_wrong_window_plan_fails_the_comparison():
    packed = _random_trellis((4, 4), 48, seed=3)
    reference = trellis._decode_in_torch(packed, "mcg", torch.float16)
    plan = trellis._packed_window_plan(48, packed.device)
    saved = plan.clone()
    try:
        plan.copy_(saved.roll(1))
        assert not torch.equal(decode_trellis(packed, "mcg", torch.float16), reference)
    finally:
        plan.copy_(saved)
    assert torch.equal(decode_trellis(packed, "mcg", torch.float16), reference)


def _compiled_binaries() -> int:
    caches = trellis._decode_kernel.device_caches
    device = torch.cuda.current_device()
    return len(caches[device][0]) if device in caches else 0


def test_no_compile_after_the_warm_up_for_any_layer():
    trellis._decode_kernel.device_caches.clear()
    warm_trellis_decode(torch.device("cuda", torch.cuda.current_device()))
    # Two value formulas ("mul1"; "3inst" and "mcg" share one) by the two 16-bit types the kernel rounds to.
    assert _compiled_binaries() == 4, f"the warm-up compiled {_compiled_binaries()} binaries"
    for packed, codebook in _cases():
        for dtype in DTYPES:
            decode_trellis(packed, codebook, dtype)
    assert _compiled_binaries() == 4, f"{_compiled_binaries() - 4} binaries compiled after the warm-up"


@gpu_test_main(exact_world_size=1, prefix="exl3_trellis_decode", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_torch_bitwise", test_kernel_matches_the_torch_decode_bitwise)
    record_check(checks, "all_65536_states", test_all_65536_codebook_states_match_bitwise)
    record_check(checks, "row_slice", test_a_row_slice_decodes_as_its_rows_of_the_whole)
    record_check(checks, "negative_control", test_a_wrong_window_plan_fails_the_comparison)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_layer)
    return {"checks": checks}


if __name__ == "__main__":
    run()
