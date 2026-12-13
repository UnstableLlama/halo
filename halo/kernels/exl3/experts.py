"""``Exl3Experts``: the routed-expert bank of a MoE block with every expert projection kept in EXL3 storage, standing
in for the Transformers container that holds the bank as stacked 3-D parameters. A bank whose experts share one
geometry runs stacked: one decode and one fused scaled rotation per projection, one grouped matmul over the routed
rows."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.exl3.linear import (
    ROTATION_BLOCK,
    BackwardWeightHold,
    Exl3Linear,
    rotate_blocks_with_scale,
)
from halo.kernels.exl3.trellis import decode_trellis
from halo.kernels.grouped_mm import GROUPED_MM_SMALL_TILE_DIM, grouped_mm, grouped_mm_grads

# The projection names a conversion stores one expert's linears under: (gate, up, down) for GLU banks and
# (up, down) for gateless MLP banks (Nemotron-H).
EXPERT_PROJECTION_NAMES: tuple[tuple[str, ...], ...] = (
    ("gate_proj", "up_proj", "down_proj"),
    ("w1", "w3", "w2"),
    ("up_proj", "down_proj"),
)
_SCALE_BUFFER_NAMES = ("suh", "svh")


def clamped_swiglu_gate(alpha: float, limit: float) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """GPT-OSS's clamped SwiGLU gate: ``(up.clamp(-limit, limit) + 1) * (gate * sigmoid(gate * alpha))`` with
    ``gate <= limit``."""

    def apply(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        clamped_gate = gate.clamp(max=limit)
        clamped_up = up.clamp(min=-limit, max=limit)
        return (clamped_up + 1) * (clamped_gate * torch.sigmoid(clamped_gate * alpha))

    return apply


class _MaskedGroupedMM(torch.autograd.Function):
    """``grouped_mm`` where trailing rows past ``offsets[-1]`` belong to unrouted dummy slots (``>= num_experts``)
    and must stay zeroed in both forward and input-grad backward."""

    @staticmethod
    def forward(ctx, rows: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor, valid_mask: torch.Tensor):
        offs = offsets.to(torch.int32)
        ctx.save_for_backward(rows, weights, offs, valid_mask)
        out = F.grouped_mm(rows, weights, offs=offs)
        return torch.where(valid_mask, out, 0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        rows, weights, offs, valid_mask = ctx.saved_tensors
        grad_rows, grad_weights = grouped_mm_grads(
            rows, weights, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        if grad_rows is not None:
            grad_rows = torch.where(valid_mask, grad_rows, 0)
        return grad_rows, grad_weights, None, None


def grouped_matmul(
    rows: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """``rows[group] @ weights[group]`` over the consecutive row groups that end at ``offsets``, differentiable in
    both operands. torch's grouped GEMM takes bf16 on CUDA only; anything else multiplies a group at a time."""
    if rows.is_cuda and weights.is_cuda and rows.dtype == torch.bfloat16 and weights.dtype == torch.bfloat16:
        if valid_mask is not None:
            return _MaskedGroupedMM.apply(rows, weights, offsets, valid_mask)
        return grouped_mm(rows, weights, offs=offsets)
    ends = offsets.tolist()
    if not ends:
        return rows.new_zeros(rows.shape[0], weights.shape[-1])
    starts = [0, *ends[:-1]]
    products = [
        rows[start:end] @ weights[group]
        for group, (start, end) in enumerate(zip(starts, ends, strict=True))
        if end > start
    ]
    tail = rows.shape[0] - ends[-1]
    if tail > 0:
        products.append(rows.new_zeros(tail, weights.shape[-1]))
    return torch.cat(products) if products else rows.new_empty(0, weights.shape[-1])


class _FrozenBankMatmul(torch.autograd.Function):
    """The grouped matmul against a bank's rotated-basis weights, saving the decode for backward only inside the
    :class:`BackwardWeightHold` budget."""

    @staticmethod
    def forward(
        ctx,
        rows: torch.Tensor,
        bank: Exl3LinearBank,
        offsets: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.bank = bank
        ctx.has_valid_mask = valid_mask is not None
        weights = bank.rotated_weights(rows.dtype)
        if ctx.needs_input_grad[0]:
            saved, held = BackwardWeightHold.lend(weights)
            flag = BackwardWeightHold.flag(held)
            if valid_mask is not None:
                ctx.save_for_backward(saved, flag, offsets, valid_mask)
            else:
                ctx.save_for_backward(saved, flag, offsets)
        return grouped_matmul(rows, weights, offsets, valid_mask)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        if ctx.has_valid_mask:
            weights, held_flag, offsets, valid_mask = ctx.saved_tensors
        else:
            weights, held_flag, offsets = ctx.saved_tensors
            valid_mask = None
        if not bool(held_flag) or weights.dtype != grad_output.dtype:
            weights = ctx.bank.rotated_weights(grad_output.dtype)
        return grouped_matmul(grad_output, weights.transpose(1, 2), offsets, valid_mask), None, None, None


def has_uniform_geometry(linears: Sequence[Exl3Linear]) -> bool:
    """Whether ``linears`` can stack: one feature shape, trellis shape (so one bitrate), codebook, device and bias
    presence."""
    if not linears:
        return False
    first = linears[0]
    return all(
        (
            linear.in_features,
            linear.out_features,
            linear.trellis.shape,
            linear.trellis.device,
            linear.codebook,
            linear.bias is None,
        )
        == (
            first.in_features,
            first.out_features,
            first.trellis.shape,
            first.trellis.device,
            first.codebook,
            first.bias is None,
        )
        for linear in linears
    )


class Exl3LinearBank(nn.Module):
    """One projection of every expert of a bank, the experts' EXL3 tensors stacked on a leading expert axis. Its
    forward is ``Exl3Linear``'s over rows sorted by expert."""

    def __init__(self, linears: Sequence[Exl3Linear]):
        """Raises unless ``linears`` share one geometry, bitrate and codebook: :func:`has_uniform_geometry`."""
        super().__init__()
        if not has_uniform_geometry(linears):
            raise ValueError("An EXL3 bank stacks experts of one shape, bitrate and codebook; these differ.")
        first = linears[0]
        self.in_features, self.out_features = first.in_features, first.out_features
        self.padded_in_features, self.padded_out_features = first.padded_in_features, first.padded_out_features
        self.codebook = first.codebook
        scale_dtype = first.suh.dtype if first.suh is not None else torch.float16
        scales = [linear.scales(scale_dtype) for linear in linears]
        self.register_buffer("trellis", torch.stack([linear.trellis for linear in linears]))
        self.register_buffer("suh", torch.stack([scale_in for scale_in, _ in scales]))
        self.register_buffer("svh", torch.stack([scale_out for _, scale_out in scales]))
        self.register_buffer(
            "bias",
            None
            if first.bias is None
            else torch.stack([linear.bias[: self.out_features] for linear in linears]).contiguous(),
        )

    def _apply(self, fn, recurse=True):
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
    def num_experts(self) -> int:
        return self.trellis.shape[0]

    @property
    def qweight(self) -> torch.Tensor:
        """The stored trellises, under the name PEFT reads a quantized layer's device from."""
        return self.trellis

    def rotated_weights(self, dtype: torch.dtype) -> torch.Tensor:
        """Every expert's ``[padded_in, padded_out]`` weight in the rotated basis, ``[experts, in, out]``: the
        experts' tiles are independent, so the bank decodes as one tall trellis."""
        return decode_trellis(self.trellis.flatten(0, 1), self.codebook, dtype).unflatten(
            0, (self.trellis.shape[0], -1)
        )

    def forward(
        self,
        rows: torch.Tensor,
        expert: torch.Tensor,
        offsets: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``rows`` are sorted by ``expert``, their owning expert per row; ``offsets`` is each expert's end row."""
        if rows.is_cuda and torch.is_autocast_enabled("cuda"):
            rows = rows.to(torch.get_autocast_dtype("cuda"))
        safe_expert = expert.clamp(max=self.num_experts - 1) if valid_mask is not None else expert
        rotated = rotate_blocks_with_scale(
            rows,
            self.suh,
            expert=safe_expert,
            padded_width=self.padded_in_features,
            out_width=self.padded_in_features,
            scale_before=True,
        )
        out = rotate_blocks_with_scale(
            _FrozenBankMatmul.apply(rotated, self, offsets, valid_mask),
            self.svh,
            expert=safe_expert,
            padded_width=self.padded_out_features,
            out_width=self.out_features,
            scale_before=False,
        )
        if self.bias is not None:
            out = out + self.bias[safe_expert].to(out.dtype)
        if valid_mask is not None:
            out = torch.where(valid_mask, out, 0)
        return out


def warm_expert_matmul(device: torch.device) -> None:
    """Load the grouped GEMM's small- and large-tile kernels on a CUDA ``device`` in the forward, input-grad and
    LoRA weight-grad layouts."""
    if device.type != "cuda":
        return
    with torch.cuda.device(device):
        # Small-tile path (M / G <= GROUPED_MM_SMALL_TILE_DIM or N <= GROUPED_MM_SMALL_TILE_DIM).
        small_rows = torch.zeros(GROUPED_MM_SMALL_TILE_DIM, ROTATION_BLOCK, dtype=torch.bfloat16, device=device)
        small_weights = torch.zeros(2, ROTATION_BLOCK, ROTATION_BLOCK, dtype=torch.bfloat16, device=device)
        small_offs = torch.tensor([1, small_rows.shape[0]], dtype=torch.int32, device=device)
        small_out = grouped_matmul(small_rows, small_weights, small_offs)
        grouped_matmul(small_out, small_weights.transpose(1, 2), small_offs)
        F.grouped_mm(small_rows.transpose(0, 1), small_out, offs=small_offs)

        # Large-tile path (M / G > GROUPED_MM_SMALL_TILE_DIM and N > GROUPED_MM_SMALL_TILE_DIM, SM90/SM100).
        large_per_group = GROUPED_MM_SMALL_TILE_DIM + 16
        large_rows = torch.zeros(2 * large_per_group, 2 * ROTATION_BLOCK, dtype=torch.bfloat16, device=device)
        large_weights = torch.zeros(2, 2 * ROTATION_BLOCK, 2 * ROTATION_BLOCK, dtype=torch.bfloat16, device=device)
        large_offs = torch.tensor([large_per_group, 2 * large_per_group], dtype=torch.int32, device=device)
        large_out = grouped_matmul(large_rows, large_weights, large_offs)
        grouped_matmul(large_out, large_weights.transpose(1, 2), large_offs)
        F.grouped_mm(large_rows.transpose(0, 1), large_out, offs=large_offs)


class Exl3Experts(nn.Module):
    """One ``Exl3Linear`` per expert and projection, registered as ``<expert>.<projection>`` so a checkpoint's
    per-expert keys land on them unrenamed; :meth:`stack_experts` then folds them into one ``Exl3LinearBank`` per
    projection. The forward is the stacked container's contract: ``hidden_states`` is ``[tokens, hidden]``,
    ``top_k_index`` and ``top_k_weights`` are ``[tokens, top_k]``, and an index equal to ``num_experts`` marks a slot
    that routes nowhere."""

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn: Callable[[torch.Tensor], torch.Tensor] | None,
        projection_names: tuple[str, ...],
        expert_buffers: Sequence[Mapping[str, Mapping[str, torch.Tensor]]],
        *,
        gate_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ):
        """``expert_buffers[e][projection]`` is that linear's EXL3 tensors, as ``Exl3Linear`` takes them. Three
        ``projection_names`` build a gated GLU bank (using ``gate_fn(gate, up)`` when given, else ``act_fn(gate) * up``);
        two build a gateless MLP bank (``act_fn(up)``)."""
        super().__init__()
        if len(projection_names) not in (2, 3):
            raise ValueError(
                f"Exl3Experts expects 2 (up, down) or 3 (gate, up, down) projections, got {projection_names}."
            )
        if len(projection_names) == 2 and (act_fn is None or gate_fn is not None):
            raise ValueError("A 2-projection gateless Exl3Experts bank requires act_fn and takes no gate_fn.")
        if len(projection_names) == 3 and act_fn is None and gate_fn is None:
            raise ValueError("A 3-projection GLU Exl3Experts bank requires act_fn or gate_fn.")
        self.num_experts = len(expert_buffers)
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.gate_fn = gate_fn
        self.projection_names = projection_names
        shapes = (
            ((hidden_dim, intermediate_dim), (hidden_dim, intermediate_dim), (intermediate_dim, hidden_dim))
            if len(projection_names) == 3
            else ((hidden_dim, intermediate_dim), (intermediate_dim, hidden_dim))
        )
        for expert_idx, buffers in enumerate(expert_buffers):
            expert = nn.Module()
            for name, (in_features, out_features) in zip(projection_names, shapes, strict=True):
                expert.add_module(name, Exl3Linear(in_features, out_features, buffers[name]))
            self.add_module(str(expert_idx), expert)

    @property
    def is_stacked(self) -> bool:
        return self.projection_names[0] in self._modules

    def stack_experts(self) -> bool:
        """Fold the loaded per-expert linears into one ``Exl3LinearBank`` per projection, registered under the
        projection's name. Idempotent. Returns whether the bank runs stacked: experts that differ in geometry within a
        projection stay one linear each."""
        if self.is_stacked:
            return True
        experts = [self.get_submodule(str(expert_idx)) for expert_idx in range(self.num_experts)]
        columns = {name: [expert.get_submodule(name) for expert in experts] for name in self.projection_names}
        if not all(has_uniform_geometry(linears) for linears in columns.values()):
            return False
        for name, linears in columns.items():
            self.add_module(name, Exl3LinearBank(linears))
        for expert_idx in range(self.num_experts):
            del self._modules[str(expert_idx)]
        return True

    def _activate(self, gate: torch.Tensor | None, up: torch.Tensor) -> torch.Tensor:
        if gate is None:
            return self.act_fn(up)
        if self.gate_fn is not None:
            return self.gate_fn(gate, up)
        return self.act_fn(gate) * up

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        if self.is_stacked:
            return self._forward_stacked(hidden_states, top_k_index, top_k_weights)
        gated = len(self.projection_names) == 3
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = expert_mask[: self.num_experts].sum(dim=(-1, -2)).nonzero().flatten().tolist()
        if not expert_hit:
            return hidden_states * 0 + top_k_weights.sum().to(hidden_states.dtype) * 0
        output = torch.zeros_like(hidden_states)
        for expert_idx in expert_hit:
            expert = self.get_submodule(str(expert_idx))
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            routed = hidden_states[token_idx]
            if gated:
                gate_name, up_name, down_name = self.projection_names
                hidden = self._activate(expert.get_submodule(gate_name)(routed), expert.get_submodule(up_name)(routed))
            else:
                up_name, down_name = self.projection_names
                hidden = self._activate(None, expert.get_submodule(up_name)(routed))
            expert_output = expert.get_submodule(down_name)(hidden) * top_k_weights[token_idx, top_k_pos, None]
            output.index_add_(0, token_idx, expert_output.to(output.dtype))
        return output

    def _forward_stacked(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        output = torch.zeros_like(hidden_states)
        if not top_k_index.numel():
            return output
        slot_expert = top_k_index.reshape(-1)
        slot_token = torch.arange(hidden_states.shape[0], device=hidden_states.device).repeat_interleave(
            top_k_index.shape[1]
        )
        slot_weight = top_k_weights.reshape(-1)
        # Fixed-shape scatter_add_ + tail dummy bucket avoids boolean-mask nonzero and bincount host syncs.
        bucket = slot_expert.clamp(min=0, max=self.num_experts).to(torch.int64)
        counts = torch.zeros(self.num_experts + 1, dtype=torch.int32, device=slot_expert.device)
        counts.scatter_add_(0, bucket, torch.ones_like(bucket, dtype=torch.int32))
        offsets = counts[: self.num_experts].cumsum(0, dtype=torch.int32)
        # Stable, so a gradient-checkpoint recompute keeps the forward's per-expert row order.
        order = torch.argsort(bucket, stable=True)
        expert = bucket[order]
        token = slot_token[order]
        valid_mask = (expert < self.num_experts).unsqueeze(-1)
        rows = hidden_states[token]
        if len(self.projection_names) == 3:
            gate, up, down = (self.get_submodule(name) for name in self.projection_names)
            hidden = self._activate(gate(rows, expert, offsets, valid_mask), up(rows, expert, offsets, valid_mask))
        else:
            up, down = (self.get_submodule(name) for name in self.projection_names)
            hidden = self._activate(None, up(rows, expert, offsets, valid_mask))
        weight = torch.where(valid_mask, slot_weight[order, None], 0)
        expert_output = down(hidden, expert, offsets, valid_mask) * weight
        return output.index_add_(0, token, expert_output.to(output.dtype))
