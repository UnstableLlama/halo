"""EXL3 trellis storage and its decode: the 16-bit state each weight reads off its tile's packed bit ring, the three
procedural codebooks, and the tensor-core order the 256 weights of a tile are stored in. A CUDA trellis decodes in
one Triton launch that computes each codebook value, any other in plain PyTorch off a lookup table, to the same
bits."""

from __future__ import annotations

from functools import cache
from typing import Literal, get_args

import torch
import triton
import triton.language as tl

Codebook = Literal["3inst", "mcg", "mul1"]

TILE_SIDE = 16
TILE_WEIGHTS = TILE_SIDE * TILE_SIDE
# Weights decoded per pass: bounds the int64 workspace (four tensors of this many elements) of a wide layer.
DECODE_CHUNK_WEIGHTS = 1 << 24

_STATE_BITS = 16
_STATES = 1 << _STATE_BITS
_WORD_BITS = 32
_WORD_MASK = (1 << _WORD_BITS) - 1
# One program's weights along a row, a power of two as ``tl.arange`` takes, and the warps it runs on: four weights a
# thread, where the kernel's three gathers a weight ran fastest.
_KERNEL_BLOCK = 1024
_KERNEL_WARPS = 8
# The 16-bit float types the kernel rounds to itself; any other dtype is cast from its fp16 decode.
_KERNEL_DTYPES = (torch.float16, torch.bfloat16)
# A state's codebook value starts from the low 32 bits of ``state * multiplier + increment``.
_STATE_HASH: dict[Codebook, tuple[int, int]] = {
    "3inst": (89226354, 64248484),
    "mcg": (0xCBAC1FED, 0),
    "mul1": (0x83DCD12D, 0),
}
# "3inst" and "mcg" keep these bits of the hash and flip those: two fp16 patterns, whose sum is the value.
_HALVES_KEPT = 0x8FFF8FFF
_HALVES_FLIPPED = 0x3B603B60
# "mul1" sums the hash's four bytes onto this fp16 pattern (1024.0, where one mantissa step is 1).
_MUL1_BASE_BITS = 0x6400


def _half_from_bits(bits: torch.Tensor) -> torch.Tensor:
    """The fp16 values whose bit patterns are the low 16 bits of ``bits``, widened to fp32."""
    signed = torch.where(bits >= 1 << 15, bits - _STATES, bits).to(torch.int16)
    return signed.view(torch.float16).float()


# The fp32 line "mul1" maps its byte sum through.
_MUL1_SCALE, _MUL1_OFFSET = _half_from_bits(torch.tensor([0x1EEE, 0xC931])).tolist()


@cache
def _codebook_table(codebook: Codebook) -> torch.Tensor:
    """The fp16 weight of each of the 65536 trellis states. Every sum below is exact in fp32, so the final cast is
    the one fp16 rounding the reference kernels' half-precision add and fused multiply-add perform."""
    multiplier, increment = _STATE_HASH[codebook]
    product = (torch.arange(_STATES, dtype=torch.int64) * multiplier + increment) & _WORD_MASK
    if codebook == "mul1":
        byte_sum = sum((product >> shift) & 0xFF for shift in (0, 8, 16, 24))
        return (_half_from_bits(byte_sum + _MUL1_BASE_BITS) * _MUL1_SCALE + _MUL1_OFFSET).to(torch.float16)
    halves = (product & _HALVES_KEPT) ^ _HALVES_FLIPPED
    return (_half_from_bits(halves & 0xFFFF) + _half_from_bits(halves >> _STATE_BITS)).to(torch.float16)


@cache
def _codebook_table_on(codebook: Codebook, device: torch.device) -> torch.Tensor:
    return _codebook_table(codebook).to(device)


def _tile_position_of_stream_position() -> list[int]:
    """Row-major tile index of each of a tile's 256 stream positions: eight per lane of the 32-lane warp that
    decodes it, laid out as the tensor-core fragment the reference kernels multiply with."""
    position = [0] * TILE_WEIGHTS
    for lane in range(32):
        row, column = (lane % 4) * 2, lane // 4
        for slot, (row_offset, column_offset) in enumerate(
            (r, c) for c in (0, TILE_SIDE // 2) for r in (0, 1, TILE_SIDE // 2, TILE_SIDE // 2 + 1)
        ):
            position[lane * 8 + slot] = (row + row_offset) * TILE_SIDE + column + column_offset
    return position


def _window_end_bits(bitrate: float) -> tuple[list[int], int]:
    """The ring bit each stream position's 16-bit state window ends at, and the ring's length in bits. A position
    adds ``bitrate`` bits; at a half-integer rate even positions add the floor and odd ones a bit more."""
    whole = int(bitrate)
    if bitrate == whole:
        return [(position + 1) * whole for position in range(TILE_WEIGHTS)], TILE_WEIGHTS * whole
    pair_bits = 2 * whole + 1
    ends = [((position + 1) // 2) * pair_bits + (0 if position % 2 else whole) for position in range(TILE_WEIGHTS)]
    return ends, TILE_WEIGHTS // 2 * pair_bits


@cache
def _state_window_plan(words_per_tile: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """For each row-major tile element: the 32-bit word its state window ends in, the word before it on the ring,
    and the right shift that drops the bits after the window. The ring is big-endian within a word."""
    ends, ring_bits = _window_end_bits(words_per_tile / TILE_SIDE)
    ring_words = ring_bits // _WORD_BITS
    stream_position = torch.tensor(_tile_position_of_stream_position()).argsort()
    end = torch.tensor(ends, dtype=torch.int64)[stream_position] + ring_bits
    last_word = (end - 1) // _WORD_BITS
    return last_word % ring_words, (last_word - 1) % ring_words, (last_word + 1) * _WORD_BITS - end


def validate_trellis(trellis: torch.Tensor, codebook: Codebook) -> None:
    """Raise unless ``trellis`` is ``[in / 16, out / 16, words]`` int16 at a bitrate ``codebook`` stores."""
    if codebook not in get_args(Codebook):
        raise ValueError(f"Unknown EXL3 codebook {codebook!r}; expected one of {get_args(Codebook)}.")
    if trellis.dtype != torch.int16 or trellis.ndim != 3:
        raise ValueError(f"An EXL3 trellis is a 3-D int16 tensor, not {tuple(trellis.shape)} {trellis.dtype}.")
    bitrate = trellis.shape[-1] / TILE_SIDE
    half_integer = bitrate in (1.5, 2.5, 3.5)
    if not (bitrate in range(1, 9) or half_integer):
        raise ValueError(
            f"An EXL3 tile holds 16 words per bit of an integer rate 1..8, or 24 / 40 / 56 at 1.5 / 2.5 / 3.5 bpw, "
            f"not {trellis.shape[-1]}."
        )
    if half_integer and codebook != "mul1":
        raise ValueError(f"The half-integer EXL3 rate {bitrate} exists only for the mul1 codebook, not {codebook!r}.")


def trellis_bitrate(trellis: torch.Tensor) -> float:
    """Bits per weight of a packed trellis, read off its tile width."""
    return trellis.shape[-1] / TILE_SIDE


@cache
def _packed_window_plan(words_per_tile: int, device: torch.device) -> torch.Tensor:
    """:func:`_state_window_plan` as one int32 per tile element: the last word's index in the low byte, the previous
    word's in the next, the shift above them."""
    last_word, previous_word, shift = _state_window_plan(words_per_tile)
    return (last_word | (previous_word << 8) | (shift << 16)).to(device=device, dtype=torch.int32)


# Left unspecialized, Triton would compile a variant per value class of each size and hash constant, some mid-run.
@triton.jit(do_not_specialize=["out_features", "out_tiles", "ring_words", "multiplier", "increment"])
def _decode_kernel(
    words_ptr,
    plan_ptr,
    out_ptr,
    out_features,
    out_tiles,
    ring_words,
    multiplier,
    increment,
    BLOCK: tl.constexpr,
    MUL1: tl.constexpr,
    BF16: tl.constexpr,
    HALVES_KEPT: tl.constexpr,
    HALVES_FLIPPED: tl.constexpr,
    MUL1_BASE: tl.constexpr,
    MUL1_SCALE: tl.constexpr,
    MUL1_OFFSET: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = cols < out_features
    plan = tl.load(plan_ptr + (row % 16) * 16 + cols % 16, mask=live, other=0)
    ring = ((row // 16) * out_tiles + cols // 16) * ring_words
    last = tl.load(words_ptr + ring + (plan & 0xFF), mask=live, other=0).to(tl.uint32, bitcast=True)
    previous = tl.load(words_ptr + ring + ((plan >> 8) & 0xFF), mask=live, other=0).to(tl.uint32, bitcast=True)
    shift = (plan >> 16).to(tl.uint32)
    # Two shifts, so a window ending on a word boundary (shift 0) never shifts by the full word width.
    state = ((last >> shift) | ((previous << (31 - shift)) << 1)) & 0xFFFF
    # The value is computed as `_codebook_table` computes it: a table of every state would be a fourth, random gather.
    product = state * multiplier.to(tl.uint32) + increment.to(tl.uint32)
    if MUL1:
        byte_sum = (product & 0xFF) + ((product >> 8) & 0xFF) + ((product >> 16) & 0xFF) + (product >> 24)
        base = (byte_sum + MUL1_BASE).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        scaled = base * MUL1_SCALE
        value = (scaled + MUL1_OFFSET).to(tl.float16)
    else:
        halves = (product & HALVES_KEPT) ^ HALVES_FLIPPED
        low = (halves & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        high = (halves >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
        value = (low.to(tl.float32) + high.to(tl.float32)).to(tl.float16)
    rounded = value.to(tl.bfloat16) if BF16 else value
    bits = rounded.to(tl.int16, bitcast=True)
    tl.store(out_ptr + row * out_features + cols, bits, mask=live)


def _decode_on_cuda(trellis: torch.Tensor, codebook: Codebook, dtype: torch.dtype) -> torch.Tensor:
    in_tiles, out_tiles, words_per_tile = trellis.shape
    kernel_dtype = dtype if dtype in _KERNEL_DTYPES else torch.float16
    in_features, out_features = in_tiles * TILE_SIDE, out_tiles * TILE_SIDE
    weight = torch.empty(in_features, out_features, dtype=torch.int16, device=trellis.device)
    if weight.numel():
        # As int32 bit patterns, so every codebook's constants are one argument type and one compiled variant.
        multiplier, increment = (value - (value >> 31 << _WORD_BITS) for value in _STATE_HASH[codebook])
        with torch.cuda.device(trellis.device):
            _decode_kernel[(in_features, triton.cdiv(out_features, _KERNEL_BLOCK))](
                # Two little-endian int16 halves are one ring word.
                trellis.contiguous().view(torch.int32),
                _packed_window_plan(words_per_tile, trellis.device),
                weight,
                out_features,
                out_tiles,
                words_per_tile // 2,
                multiplier,
                increment,
                BLOCK=_KERNEL_BLOCK,
                MUL1=codebook == "mul1",
                BF16=kernel_dtype == torch.bfloat16,
                HALVES_KEPT=_HALVES_KEPT,
                HALVES_FLIPPED=_HALVES_FLIPPED,
                MUL1_BASE=_MUL1_BASE_BITS,
                MUL1_SCALE=_MUL1_SCALE,
                MUL1_OFFSET=_MUL1_OFFSET,
                num_warps=_KERNEL_WARPS,
            )
    return weight.view(kernel_dtype).to(dtype)


def _decode_in_torch(trellis: torch.Tensor, codebook: Codebook, dtype: torch.dtype) -> torch.Tensor:
    in_tiles, out_tiles, words_per_tile = trellis.shape
    weight = torch.empty(in_tiles * TILE_SIDE, out_tiles * TILE_SIDE, dtype=dtype, device=trellis.device)
    if not weight.numel():
        return weight
    last_word, previous_word, shift = (index.to(trellis.device) for index in _state_window_plan(words_per_tile))
    table = _codebook_table_on(codebook, trellis.device).to(dtype)
    rows_per_pass = max(1, DECODE_CHUNK_WEIGHTS // (out_tiles * TILE_WEIGHTS))
    for start in range(0, in_tiles, rows_per_pass):
        halves = trellis[start : start + rows_per_pass].to(torch.int64) & 0xFFFF
        words = halves[..., 0::2] | (halves[..., 1::2] << _STATE_BITS)
        window = (words[..., previous_word] << _WORD_BITS) | words[..., last_word]
        tiles = table[(window >> shift) & (_STATES - 1)]
        rows = tiles.shape[0]
        weight[start * TILE_SIDE : (start + rows) * TILE_SIDE] = (
            tiles.view(rows, out_tiles, TILE_SIDE, TILE_SIDE).permute(0, 2, 1, 3).reshape(rows * TILE_SIDE, -1)
        )
    return weight


def decode_trellis(trellis: torch.Tensor, codebook: Codebook, dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """The rotated-basis ``[in, out]`` weight ``trellis`` stores, each element rounded once from its fp16 codebook
    value to ``dtype``. Raises on a trellis :func:`validate_trellis` refuses."""
    validate_trellis(trellis, codebook)
    decode = _decode_on_cuda if trellis.is_cuda else _decode_in_torch
    return decode(trellis, codebook, dtype)


def warm_trellis_decode(device: torch.device) -> None:
    """Compile the decode kernel on a CUDA ``device``: a variant per value formula ("mul1", and the one "3inst" and
    "mcg" share) and per type of :data:`_KERNEL_DTYPES`, each serving every bitrate."""
    if device.type == "cuda":
        trellis = torch.zeros(1, 1, TILE_SIDE, dtype=torch.int16, device=device)
        for codebook in ("mul1", "mcg"):
            for dtype in _KERNEL_DTYPES:
                decode_trellis(trellis, codebook, dtype)
