"""``Exl3Linear``: an ``nn.Linear`` whose frozen weight stays in EXL3 storage and is decoded inside each matmul, the
bounded hold that lends a forward's decode to its backward, and the block Hadamard rotation around that matmul."""

from __future__ import annotations

import weakref
from collections.abc import Mapping
from functools import cache

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.exl3.trellis import TILE_SIDE, Codebook, decode_trellis, trellis_bitrate, validate_trellis

# The rotation EXL3 quantizes in: block-diagonal Sylvester-Hadamard at this width on both sides of the weight.
ROTATION_BLOCK = 128
EXL3_BUFFER_NAMES = ("trellis", "suh", "svh", "su", "sv", "bias", "mcg", "mul1")
# Elements rotated per pass: bounds the wide workspace (two tensors of this many elements) of a vocabulary-wide output.
ROTATION_CHUNK_ELEMENTS = 1 << 25
# Default bytes of decoded weight autograd graphs may hold for their backward on <=32 GiB GPUs / CPU; larger GPUs
# (H100/H200/B200/B300/RTX 6000 PRO, >=48 GiB VRAM) raise the budget so stacked MoE expert banks also reuse their
# checkpoint-recomputed decode in backward.
BACKWARD_WEIGHT_BYTES = 1 << 29
LARGE_VRAM_BACKWARD_WEIGHT_BYTES = 1 << 32
_LARGE_VRAM_THRESHOLD_BYTES = 48 << 30
# The float types the rotation kernel is compiled for; any other rotates in PyTorch.
ROTATION_KERNEL_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

_ROTATION_STAGES = ROTATION_BLOCK.bit_length() - 1
# Rows of one block a program transforms together, and the warps that keep the 128-wide butterfly in registers.
_KERNEL_ROWS = 8
_KERNEL_WARPS = 2
_SCALE_BUFFER_NAMES = ("suh", "svh")


@cache
def _rotation(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """The orthonormal ``ROTATION_BLOCK``-wide Sylvester-Hadamard matrix; symmetric, so its own inverse."""
    hadamard = torch.ones(1, 1, dtype=torch.float64)
    while hadamard.shape[0] < ROTATION_BLOCK:
        hadamard = torch.kron(torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64), hadamard)
    return (hadamard / ROTATION_BLOCK**0.5).to(device=device, dtype=dtype)


@triton.jit(do_not_specialize=["n_rows", "in_width", "out_width", "padded_width"])
def _rotate_kernel(
    x_ptr,
    scale_ptr,
    expert_ptr,
    out_ptr,
    n_rows,
    in_width,
    out_width,
    padded_width,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    STAGES: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    PER_EXPERT_SCALE: tl.constexpr,
    SCALE_BEFORE: tl.constexpr,
):
    hadamard_scale: tl.constexpr = BLOCK**-0.5
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live_rows = rows < n_rows
    live_in = live_rows[:, None] & (cols[None, :] < in_width)
    block = tl.load(x_ptr + rows[:, None] * in_width + cols[None, :], mask=live_in, other=0.0).to(tl.float32)
    if HAS_SCALE:
        if PER_EXPERT_SCALE:
            experts = tl.load(expert_ptr + rows, mask=live_rows, other=0).to(tl.int64)
            scale_val = tl.load(
                scale_ptr + experts[:, None] * padded_width + cols[None, :], mask=live_rows[:, None], other=0.0
            ).to(tl.float32)
        else:
            scale_val = tl.load(scale_ptr + cols, mask=cols < padded_width, other=0.0).to(tl.float32)[None, :]
        if SCALE_BEFORE:
            block = block * scale_val
    # Each stage sends (even, odd) neighbours to (sums, differences): log2(BLOCK) of them are the Sylvester matrix.
    for _ in tl.static_range(STAGES):
        even, odd = tl.split(tl.reshape(block, (ROWS, BLOCK // 2, 2)))
        block = tl.reshape(tl.permute(tl.join(even + odd, even - odd), (0, 2, 1)), (ROWS, BLOCK))
    block = block * hadamard_scale
    if HAS_SCALE and not SCALE_BEFORE:
        block = block * scale_val
    live_out = live_rows[:, None] & (cols[None, :] < out_width)
    tl.store(out_ptr + rows[:, None] * out_width + cols[None, :], block.to(out_ptr.dtype.element_ty), mask=live_out)


def _launch_rotate_kernel(
    x: torch.Tensor,
    scale: torch.Tensor | None,
    expert: torch.Tensor | None,
    padded_width: int,
    out_width: int,
    *,
    scale_before: bool,
) -> torch.Tensor:
    in_width = x.shape[-1]
    x_2d = x.contiguous().reshape(-1, in_width)
    n_rows = x_2d.shape[0]
    out_2d = torch.empty((n_rows, out_width), dtype=x.dtype, device=x.device)
    if n_rows:
        has_scale = scale is not None
        per_expert = expert is not None
        scale_arg = scale.contiguous() if has_scale else x_2d
        expert_arg = expert.contiguous() if per_expert else x_2d
        with torch.cuda.device(x.device):
            _rotate_kernel[(triton.cdiv(n_rows, _KERNEL_ROWS), padded_width // ROTATION_BLOCK)](
                x_2d,
                scale_arg,
                expert_arg,
                out_2d,
                n_rows,
                in_width,
                out_width,
                padded_width,
                ROWS=_KERNEL_ROWS,
                BLOCK=ROTATION_BLOCK,
                STAGES=_ROTATION_STAGES,
                HAS_SCALE=has_scale,
                PER_EXPERT_SCALE=per_expert,
                SCALE_BEFORE=scale_before,
                num_warps=_KERNEL_WARPS,
            )
    return out_2d.view(*x.shape[:-1], out_width)


class _BlockRotation(torch.autograd.Function):
    """The rotation as one kernel launch. The matrix is symmetric, so the backward is the same launch."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        width = x.shape[-1]
        return _launch_rotate_kernel(x, None, None, width, width, scale_before=False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return _BlockRotation.forward(None, grad_output)


class _ScaledBlockRotation(torch.autograd.Function):
    """Fused pad/unpad, per-channel (or per-expert) scale multiply and Sylvester-Hadamard block rotation in one kernel
    launch, saving only the compact scale buffer (and expert indices) instead of an expanded ``[M, D]`` tensor."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scale: torch.Tensor,
        expert: torch.Tensor | None,
        padded_width: int,
        out_width: int,
        scale_before: bool,
    ) -> torch.Tensor:
        ctx.in_width = x.shape[-1]
        ctx.padded_width = padded_width
        ctx.scale_before = scale_before
        ctx.has_expert = expert is not None
        if expert is not None:
            ctx.save_for_backward(scale, expert)
        else:
            ctx.save_for_backward(scale)
        return _launch_rotate_kernel(x, scale, expert, padded_width, out_width, scale_before=scale_before)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.has_expert:
            scale, expert = ctx.saved_tensors
        else:
            (scale,) = ctx.saved_tensors
            expert = None
        grad_x = _launch_rotate_kernel(
            grad_output,
            scale,
            expert,
            ctx.padded_width,
            ctx.in_width,
            scale_before=not ctx.scale_before,
        )
        return grad_x, None, None, None, None, None


def _validate_rotation_width(width: int) -> None:
    if width <= 0 or width % ROTATION_BLOCK:
        raise ValueError(
            f"rotate_blocks expects a positive trailing dimension divisible by {ROTATION_BLOCK}, got {width}."
        )


def rotate_blocks(x: torch.Tensor) -> torch.Tensor:
    """Rotate the last axis block by block, accumulating in at least fp32."""
    _validate_rotation_width(x.shape[-1])
    if x.is_cuda and x.dtype in ROTATION_KERNEL_DTYPES:
        return _BlockRotation.apply(x)
    wide = torch.promote_types(x.dtype, torch.float32)
    rotation = _rotation(x.device, wide)
    rows = x.reshape(-1, x.shape[-1])
    if not rows.shape[0]:
        return x.clone()
    rows_per_pass = max(1, ROTATION_CHUNK_ELEMENTS // x.shape[-1])
    rotated = [
        (chunk.to(wide).unflatten(-1, (-1, ROTATION_BLOCK)) @ rotation).flatten(-2).to(x.dtype)
        for chunk in rows.split(rows_per_pass)
    ]
    return (rotated[0] if len(rotated) == 1 else torch.cat(rotated)).view(x.shape)


def rotate_blocks_with_scale(
    x: torch.Tensor,
    scale: torch.Tensor,
    *,
    padded_width: int,
    out_width: int,
    scale_before: bool,
    expert: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused pad/unpad, per-channel (or per-expert) scale multiply and block Hadamard rotation. Runs one Triton
    kernel on CUDA for :data:`ROTATION_KERNEL_DTYPES` and plain PyTorch elsewhere."""
    _validate_rotation_width(padded_width)
    if x.is_cuda and x.dtype in ROTATION_KERNEL_DTYPES:
        return _ScaledBlockRotation.apply(x, scale, expert, padded_width, out_width, scale_before)
    wide = torch.promote_types(x.dtype, torch.float32)
    scale_view = scale[expert].to(wide) if expert is not None else scale.to(wide)
    work = x.to(wide)
    if scale_before:
        if work.shape[-1] < padded_width:
            work = F.pad(work, (0, padded_width - work.shape[-1]))
        out = rotate_blocks(work * scale_view)
        return out[..., :out_width].to(x.dtype)
    out = rotate_blocks(work) * scale_view
    return out[..., :out_width].to(x.dtype)


def warm_block_rotation(device: torch.device, *, with_expert_banks: bool = False) -> None:
    """Compile the rotation kernels on a CUDA ``device`` for each of :data:`ROTATION_KERNEL_DTYPES`."""
    if device.type != "cuda":
        return
    scale_1d = torch.ones(ROTATION_BLOCK, dtype=torch.float16, device=device)
    scale_2d = torch.ones(1, ROTATION_BLOCK, dtype=torch.float16, device=device)
    expert = torch.zeros(1, dtype=torch.int64, device=device)
    for dtype in ROTATION_KERNEL_DTYPES:
        x = torch.zeros(1, ROTATION_BLOCK, dtype=dtype, device=device)
        rotate_blocks(x)
        for scale_before in (True, False):
            rotate_blocks_with_scale(
                x, scale_1d, padded_width=ROTATION_BLOCK, out_width=ROTATION_BLOCK, scale_before=scale_before
            )
            if with_expert_banks:
                rotate_blocks_with_scale(
                    x,
                    scale_2d,
                    expert=expert,
                    padded_width=ROTATION_BLOCK,
                    out_width=ROTATION_BLOCK,
                    scale_before=scale_before,
                )


def _signs_from_bitfield(bitfield: torch.Tensor) -> torch.Tensor:
    """The ±1 vector early EXL3 conversions pack sixteen to an int16, least significant bit first."""
    bits = (bitfield.to(torch.int32).unsqueeze(-1) >> torch.arange(TILE_SIDE, device=bitfield.device)) & 1
    return (1 - 2 * bits).flatten().to(torch.float16)


def resolve_backward_weight_bytes(device: torch.device) -> int:
    """Live backward-weight cache budget for ``device``: :data:`BACKWARD_WEIGHT_BYTES` on CPU and <=32 GiB GPUs,
    :data:`LARGE_VRAM_BACKWARD_WEIGHT_BYTES` on >=48 GiB GPUs (H100/H200/B200/B300/RTX 6000 PRO)."""
    if device.type == "cuda":
        try:
            total_memory = torch.cuda.get_device_properties(device).total_memory
        except (AssertionError, RuntimeError):
            return BACKWARD_WEIGHT_BYTES
        if total_memory >= _LARGE_VRAM_THRESHOLD_BYTES:
            return LARGE_VRAM_BACKWARD_WEIGHT_BYTES
    return BACKWARD_WEIGHT_BYTES


_HELD_TRUE = torch.tensor(True)
_HELD_FALSE = torch.tensor(False)


class BackwardWeightHold:
    """The decoded weights live graphs keep for their backward, counted against the active byte budget."""

    held_bytes = 0

    @classmethod
    def lend(cls, weight: torch.Tensor, *, budget: int | None = None) -> tuple[torch.Tensor, bool]:
        """``(weight, True)`` counted until freed if the budget has room; otherwise ``(stand_in, False)`` over one
        element of ``weight.shape`` so non-reentrant checkpointing's saved-tensor shape check still passes."""
        limit = resolve_backward_weight_bytes(weight.device) if budget is None else budget
        size = weight.numel() * weight.element_size()
        if cls.held_bytes + size > limit:
            return weight.new_zeros(()).expand(weight.shape), False
        finalizer = weakref.finalize(weight, cls._release, size)
        finalizer.atexit = False
        cls.held_bytes += size
        return weight, True

    @staticmethod
    def flag(held: bool) -> torch.Tensor:
        """A zero-allocation CPU bool flag to save beside the tensor so ``checkpoint(use_reentrant=False)`` and
        ``save_on_cpu()`` both pair each recomputed tensor with its own held/stand-in status."""
        return _HELD_TRUE if held else _HELD_FALSE

    @classmethod
    def _release(cls, size: int) -> None:
        cls.held_bytes -= size


class _FrozenTrellisMatmul(torch.autograd.Function):
    """``x @ W`` against the rotated-basis weight. The decode is saved for the backward only inside the
    :class:`BackwardWeightHold` budget, and as a saved tensor, so a non-reentrant checkpoint drops the first pass's
    copy and its recomputation supplies the backward's; past the budget the backward decodes again."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, linear: Exl3Linear) -> torch.Tensor:
        ctx.linear = linear
        weight = linear.rotated_weight(x.dtype)
        if ctx.needs_input_grad[0]:
            saved, held = BackwardWeightHold.lend(weight)
            ctx.save_for_backward(saved, BackwardWeightHold.flag(held))
        return x @ weight

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        weight, held_flag = ctx.saved_tensors
        if not bool(held_flag) or weight.dtype != grad_output.dtype:
            weight = ctx.linear.rotated_weight(grad_output.dtype)
        return grad_output @ weight.T, None


class Exl3Linear(nn.Linear):
    """Holds a converted linear's EXL3 tensors as buffers under the checkpoint's own names. The effective weight is
    ``diag(suh) · H · decode(trellis) · H · diag(svh)`` in ``[in, out]`` orientation, each side padded to the
    rotation block; the forward rotates the activations instead of the weight."""

    def __init__(self, in_features: int, out_features: int, buffers: Mapping[str, torch.Tensor]):
        """``buffers`` maps :data:`EXL3_BUFFER_NAMES` to the module's tensors, or to placeholders a weight loader
        fills. Raises on a name outside that set, a missing trellis or scale vector, and a geometry the trellis
        cannot hold."""
        nn.Module.__init__(self)
        self.in_features = in_features
        self.out_features = out_features
        if in_features <= 0 or out_features <= 0:
            raise ValueError(f"Exl3Linear needs positive dimensions, got ({in_features}, {out_features}).")
        if unknown := set(buffers) - set(EXL3_BUFFER_NAMES):
            raise ValueError(f"Unknown EXL3 tensors {sorted(unknown)}; a quantized linear stores {EXL3_BUFFER_NAMES}.")
        for name in EXL3_BUFFER_NAMES:
            self.register_buffer(name, buffers.get(name))
        if self.trellis is None:
            raise ValueError("An EXL3 linear needs its trellis tensor.")
        for side, packed in (("suh", "su"), ("svh", "sv")):
            if getattr(self, side) is None and getattr(self, packed) is None:
                raise ValueError(f"An EXL3 linear needs its {side!r} scale vector (or the packed {packed!r} signs).")
        validate_trellis(self.trellis, self.codebook)
        self.padded_in_features = self.trellis.shape[0] * TILE_SIDE
        self.padded_out_features = self.trellis.shape[1] * TILE_SIDE
        for name, features, padded in (
            ("in_features", in_features, self.padded_in_features),
            ("out_features", out_features, self.padded_out_features),
        ):
            if padded % ROTATION_BLOCK or not padded - ROTATION_BLOCK < features <= padded:
                raise ValueError(
                    f"The trellis {tuple(self.trellis.shape)} stores {padded} {name}, which is not {features} "
                    f"padded up to a multiple of {ROTATION_BLOCK}: the checkpoint is not this layer's."
                )
        if self.bias is not None and self.bias.shape not in ((out_features,), (self.padded_out_features,)):
            raise ValueError(
                f"The bias {tuple(self.bias.shape)} does not match out_features {out_features} "
                f"(or padded {self.padded_out_features}): the checkpoint is not this layer's."
            )
        # What `.weight` reports, so a caller sizing an adapter off the base layer's weight follows the run.
        self.dense_dtype = torch.float16

    def _apply(self, fn, recurse=True):
        # Preserve exact fp16/fp32 scale bits if a caller casts the model with `.bfloat16()` / `.to(torch.bfloat16)`.
        orig_scales = {
            name: buf
            for name in _SCALE_BUFFER_NAMES
            if (buf := self._buffers.get(name)) is not None and buf.dtype in (torch.float16, torch.float32)
        }
        result = super()._apply(fn, recurse=recurse)
        for name, orig in orig_scales.items():
            buf = self._buffers.get(name)
            if buf is not None and buf.dtype == torch.bfloat16:
                self._buffers[name] = orig if buf.device == orig.device else orig.to(device=buf.device)
        return result

    @property
    def codebook(self) -> Codebook:
        if self.mul1 is not None:
            return "mul1"
        return "mcg" if self.mcg is not None else "3inst"

    @property
    def bits_per_weight(self) -> float:
        return trellis_bitrate(self.trellis)

    @property
    def qweight(self) -> torch.Tensor:
        """The stored trellis, under the name PEFT reads a quantized layer's device from before it tries ``weight``."""
        return self.trellis

    @property
    def weight(self) -> torch.Tensor:
        """The dense ``[out, in]`` weight, decoded on every read: a view for inspection, never a parameter. Built a
        band of input rows at a time, so a vocabulary-wide head costs its own size plus one band of workspace."""
        wide = torch.promote_types(self.dense_dtype, torch.float32)
        scale_in, scale_out = self.scales(wide)
        dense = torch.empty(self.in_features, self.out_features, dtype=self.dense_dtype, device=self.trellis.device)
        blocks_per_band = max(1, ROTATION_CHUNK_ELEMENTS // (self.padded_out_features * ROTATION_BLOCK))
        band_rows = blocks_per_band * ROTATION_BLOCK
        for start in range(0, self.in_features, band_rows):
            padded_rows = slice(start, min(start + band_rows, self.padded_in_features))
            rotated = self.rotated_weight(wide, padded_rows)
            band = rotate_blocks(rotate_blocks(rotated.T).T * scale_in[padded_rows].unsqueeze(1)) * scale_out
            rows = slice(start, min(padded_rows.stop, self.in_features))
            dense[rows] = band[: rows.stop - rows.start, : self.out_features]
        return dense.T

    def rotated_weight(self, dtype: torch.dtype, rows: slice | None = None) -> torch.Tensor:
        """The ``[padded_in, padded_out]`` weight in the rotated basis the trellis stores, or the ``rows`` of it: a
        slice of input rows on tile boundaries."""
        if rows is None:
            trellis = self.trellis
        else:
            start = 0 if rows.start is None else rows.start
            stop = self.padded_in_features if rows.stop is None else rows.stop
            if start % TILE_SIDE or stop % TILE_SIDE:
                raise ValueError(f"rotated_weight slice {rows} must align to {TILE_SIDE}-row tile boundaries.")
            trellis = self.trellis[start // TILE_SIDE : stop // TILE_SIDE]
        return decode_trellis(trellis, self.codebook, dtype)

    def _raw_scales(self) -> tuple[torch.Tensor, torch.Tensor]:
        scale_in = self.suh if self.suh is not None else _signs_from_bitfield(self.su)
        scale_out = self.svh if self.svh is not None else _signs_from_bitfield(self.sv)
        return scale_in, scale_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        scale_in, scale_out = self._raw_scales()
        rotated = rotate_blocks_with_scale(
            x,
            scale_in,
            padded_width=self.padded_in_features,
            out_width=self.padded_in_features,
            scale_before=True,
        )
        y = rotate_blocks_with_scale(
            _FrozenTrellisMatmul.apply(rotated, self),
            scale_out,
            padded_width=self.padded_out_features,
            out_width=self.out_features,
            scale_before=False,
        )
        return y if self.bias is None else y + self.bias[: self.out_features].to(y.dtype)

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, bits_per_weight={self.bits_per_weight:g}, codebook={self.codebook}"

    def scales(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """The input and output scale vectors, each padded side long, unpacked from the sign bitfields if need be."""
        scale_in, scale_out = self._raw_scales()
        return scale_in.to(dtype), scale_out.to(dtype)
