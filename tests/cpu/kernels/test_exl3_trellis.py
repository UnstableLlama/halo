#!/usr/bin/env python
"""The pure-PyTorch EXL3 trellis decode against a scalar transliteration of ExLlamaV3's packer, codebooks and tile
order: one Python integer per tile ring, no tensor indexing shared with the code under test."""

import struct
from typing import get_args

import pytest
import torch

from halo.kernels.exl3 import trellis as trellis_mod
from halo.kernels.exl3.trellis import DECODE_CHUNK_WEIGHTS, Codebook, decode_trellis, trellis_bitrate, validate_trellis

BITRATES = (1, 2, 3, 4, 5, 6, 7, 8, 1.5, 2.5, 3.5)


def _half(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def _round_to_half(value: float) -> float:
    return struct.unpack("<e", struct.pack("<e", value))[0]


def _reference_codebook(codebook: str, state: int) -> float:
    """``decode_3inst`` of ExLlamaV3's ``codebook.cuh`` for one state."""
    if codebook == "mul1":
        product = (state * 0x83DCD12D) & 0xFFFFFFFF
        byte_sum = sum(product.to_bytes(4, "little")) + 0x6400
        return _round_to_half(_half(byte_sum) * _half(0x1EEE) + _half(0xC931))
    product = state * 0xCBAC1FED if codebook == "mcg" else state * 89226354 + 64248484
    halves = ((product & 0xFFFFFFFF) & 0x8FFF8FFF) ^ 0x3B603B60
    return _round_to_half(_half(halves) + _half(halves >> 16))


def _step_bits(bitrate: float) -> list[int]:
    whole = int(bitrate)
    return [whole + (1 if bitrate != whole and position % 2 else 0) for position in range(256)]


def _pack_tile(symbols: list[int], bitrate: float) -> tuple[list[int], list[int]]:
    """Pack one tile as ``pack_trellis`` does (symbols most significant first, 16-bit words swapped pairwise into
    32-bit ones) and return its int16 words with the state each stream position must decode to."""
    steps = _step_bits(bitrate)
    ring, ring_bits = 0, sum(steps)
    for symbol, bits in zip(symbols, steps, strict=True):
        ring = (ring << bits) | (symbol & ((1 << bits) - 1))
    doubled = (ring << ring_bits) | ring
    states, end = [], 0
    for bits in steps:
        end += bits
        states.append((doubled >> (ring_bits - end)) & 0xFFFF)
    big_endian_words = [(ring >> (ring_bits - 16 * (i + 1))) & 0xFFFF for i in range(ring_bits // 16)]
    swapped = [big_endian_words[i ^ 1] for i in range(len(big_endian_words))]
    return [word - 0x10000 if word >= 0x8000 else word for word in swapped], states


def _tile_position(stream_position: int) -> tuple[int, int]:
    """``tensor_core_perm`` of ExLlamaV3's ``quantize.py``: (row, column) of a stream position."""
    lane, slot = divmod(stream_position, 8)
    row = (lane % 4) * 2 + (0, 1, 8, 9)[slot % 4]
    return row, lane // 4 + (8 if slot >= 4 else 0)


def test_state_hash_keys_match_codebook_literal():
    assert set(trellis_mod._STATE_HASH) == set(get_args(Codebook))


@pytest.mark.parametrize("codebook", ["3inst", "mcg", "mul1"])
@pytest.mark.parametrize("bitrate", BITRATES)
def test_decode_matches_the_scalar_reference(bitrate, codebook):
    if bitrate != int(bitrate) and codebook != "mul1":
        pytest.skip("half-integer rates are mul1 only")
    generator = torch.Generator().manual_seed(int(bitrate * 2))
    in_tiles, out_tiles = 2, 3
    words, expected = [], torch.empty(in_tiles * 16, out_tiles * 16, dtype=torch.float64)
    for in_tile in range(in_tiles):
        row_words = []
        for out_tile in range(out_tiles):
            symbols = torch.randint(0, 512, (256,), generator=generator).tolist()
            tile_words, states = _pack_tile(symbols, bitrate)
            row_words.append(tile_words)
            for position, state in enumerate(states):
                row, column = _tile_position(position)
                expected[in_tile * 16 + row, out_tile * 16 + column] = _reference_codebook(codebook, state)
        words.append(row_words)
    trellis = torch.tensor(words, dtype=torch.int16)

    assert trellis_bitrate(trellis) == bitrate
    decoded = decode_trellis(trellis, codebook)
    assert decoded.dtype == torch.float16
    assert torch.equal(decoded.double(), expected)


def test_the_3inst_codebook_has_the_scale_exllamav3_quantizes_to():
    """``codebook_scale`` in ExLlamaV3's ``quantize.py`` is the standard deviation of the 3INST codebook."""
    trellis = torch.randint(
        -32768, 32767, (64, 64, 128), dtype=torch.int16, generator=torch.Generator().manual_seed(1)
    )
    assert abs(decode_trellis(trellis, "3inst").double().std().item() - 1.24371088) < 5e-3


def test_chunked_decode_equals_one_pass(monkeypatch):
    trellis = torch.randint(-32768, 32767, (6, 5, 48), dtype=torch.int16, generator=torch.Generator().manual_seed(3))
    whole = decode_trellis(trellis, "mcg")
    monkeypatch.setattr("halo.kernels.exl3.trellis.DECODE_CHUNK_WEIGHTS", 5 * 256 * 2)
    assert DECODE_CHUNK_WEIGHTS != 5 * 256 * 2
    assert torch.equal(decode_trellis(trellis, "mcg"), whole)


def test_output_dtype_rounds_the_fp16_value_once():
    trellis = torch.randint(-32768, 32767, (2, 2, 64), dtype=torch.int16, generator=torch.Generator().manual_seed(4))
    half = decode_trellis(trellis, "3inst")
    assert torch.equal(decode_trellis(trellis, "3inst", torch.bfloat16), half.to(torch.bfloat16))
    assert torch.equal(decode_trellis(trellis, "3inst", torch.float64), half.double())


def test_empty_trellis_returns_empty_weight():
    empty = torch.empty(0, 2, 48, dtype=torch.int16)
    decoded = decode_trellis(empty, "mcg", torch.float16)
    assert decoded.shape == (0, 32) and decoded.dtype == torch.float16


@pytest.mark.parametrize(
    ("trellis", "codebook", "message"),
    [
        (torch.zeros(1, 1, 48, dtype=torch.int32), "3inst", "int16"),
        (torch.zeros(1, 48, dtype=torch.int16), "3inst", "3-D"),
        (torch.zeros(1, 1, 50, dtype=torch.int16), "3inst", "16 words per bit"),
        (torch.zeros(1, 1, 144, dtype=torch.int16), "3inst", "16 words per bit"),
        (torch.zeros(1, 1, 40, dtype=torch.int16), "mcg", "mul1"),
        (torch.zeros(1, 1, 48, dtype=torch.int16), "2mad", "Unknown EXL3 codebook"),
    ],
)
def test_a_malformed_trellis_is_refused(trellis, codebook, message):
    with pytest.raises(ValueError, match=message):
        validate_trellis(trellis, codebook)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
