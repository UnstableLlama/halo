"""LoRA over a stacked EXL3 expert bank: the PEFT tuner layer for an ``Exl3LinearBank``, its two factors stacked on
the expert axis and applied through the grouped matmul the bank's rows are already sorted for."""

from __future__ import annotations

import torch
import torch.nn as nn
from peft import LoraConfig
from peft.tuners.lora.layer import LoraLayer
from peft.utils import transformers_weight_conversion as _peft_transformers_conv

from halo.kernels.exl3.experts import Exl3LinearBank, grouped_matmul
from halo.kernels.grouped_mm import GROUPED_MM_STRIDE_ALIGNMENT_BYTES

# Ranks and dimensions whose bf16 factor rows meet the grouped GEMM's stride alignment.
_RANK_MULTIPLE = GROUPED_MM_STRIDE_ALIGNMENT_BYTES // torch.bfloat16.itemsize
_peft_moe_conv_patched = False


class StackedLoraFactor(nn.Module):
    """One LoRA factor of every expert of a bank: ``weight`` is ``[experts, in, out]``, a row group's right operand.
    A module, so its saved key ends in ``.weight`` as a stock PEFT factor's does."""

    def __init__(self, experts: int, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(experts, in_features, out_features))


class Exl3LinearBankLora(nn.Module, LoraLayer):
    """Adds each expert's ``scaling * dropout(x) @ A @ B`` to the frozen bank's output. ``lora_A[adapter].weight`` is
    ``[experts, in_features, r]`` and ``lora_B[adapter].weight`` ``[experts, r, out_features]``, at the projection's
    own width, not the trellis's padded one."""

    def __init__(
        self,
        base_layer: Exl3LinearBank,
        adapter_name: str,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        init_lora_weights: bool | str = True,
        use_rslora: bool = False,
        use_dora: bool = False,
        lora_bias: bool = False,
        config: LoraConfig | None = None,
        **kwargs,
    ):
        super().__init__()
        LoraLayer.__init__(self, base_layer, **kwargs)
        self._active_adapter = adapter_name
        self.update_layer(
            adapter_name,
            r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            init_lora_weights=init_lora_weights,
            use_rslora=use_rslora,
            use_dora=use_dora,
            lora_bias=lora_bias,
            config=config,
        )

    def update_layer(
        self,
        adapter_name: str,
        r: int,
        lora_alpha: int,
        lora_dropout: float = 0.0,
        init_lora_weights: bool | str = True,
        use_rslora: bool = False,
        use_dora: bool = False,
        lora_bias: bool = False,
        inference_mode: bool = False,
        config: LoraConfig | None = None,
        **kwargs,
    ) -> None:
        """Raises on a rank or bank width the grouped GEMM cannot stride, and on DoRA, a LoRA bias or a non-default
        init, none of which the stacked factors implement."""
        if config is not None:
            lora_dropout = config.lora_dropout
            init_lora_weights = config.init_lora_weights
            use_rslora = bool(config.use_rslora)
            use_dora = bool(config.use_dora)
            lora_bias = bool(config.lora_bias)
            inference_mode = bool(config.inference_mode)
        if r <= 0 or r % _RANK_MULTIPLE:
            raise ValueError(
                f"lora_r={r} cannot adapt an EXL3 expert bank: torch's grouped GEMM reads bf16 operands in strides "
                f"of {GROUPED_MM_STRIDE_ALIGNMENT_BYTES} bytes, so the rank must be a positive multiple of "
                f"{_RANK_MULTIPLE}. Set lora_r to one, or keep the expert projections out of lora_target_modules."
            )
        if self.in_features % _RANK_MULTIPLE or self.out_features % _RANK_MULTIPLE:
            raise ValueError(
                f"Exl3LinearBank ({self.in_features} -> {self.out_features}) has a width not divisible by "
                f"{_RANK_MULTIPLE}, which torch's bf16 grouped GEMM cannot stride for stacked LoRA factors."
            )
        unsupported = {
            "use_dora": use_dora,
            "lora_bias": lora_bias,
            "init_lora_weights": init_lora_weights is not True,
        }
        if refused := [name for name, requested in unsupported.items() if requested]:
            raise ValueError(
                f"{', '.join(refused)} is not implemented for the stacked LoRA of an EXL3 expert bank, which has "
                f"plain factors with the default init only. Drop the setting, or keep the expert projections out of "
                f"lora_target_modules."
            )
        bank = self.get_base_layer()
        self.r[adapter_name] = r
        self.lora_alpha[adapter_name] = lora_alpha
        self.scaling[adapter_name] = lora_alpha / r**0.5 if use_rslora else lora_alpha / r
        self.use_rslora[adapter_name] = use_rslora
        self.use_dora[adapter_name] = False
        self.lora_bias[adapter_name] = False
        self.lora_dropout[adapter_name] = nn.Dropout(lora_dropout) if lora_dropout > 0.0 else nn.Identity()
        self.lora_A[adapter_name] = StackedLoraFactor(bank.num_experts, self.in_features, r)
        self.lora_B[adapter_name] = StackedLoraFactor(bank.num_experts, r, self.out_features)
        # PEFT's default for a linear: A uniform within 1 / sqrt(fan_in) per expert, B zero.
        nn.init.uniform_(self.lora_A[adapter_name].weight, -(self.in_features**-0.5), self.in_features**-0.5)
        self._move_adapter_to_device_of_base_layer(adapter_name)
        self.set_adapter(self.active_adapters, inference_mode=inference_mode)

    def merge(self, safe_merge: bool = False, adapter_names: list[str] | None = None) -> None:
        raise NotImplementedError(
            "An EXL3 expert bank's weights are its trellises, which hold no delta. Merge the adapter onto the dense "
            "checkpoint the conversion was made from."
        )

    def unmerge(self) -> None:
        raise NotImplementedError("An EXL3 expert bank is never merged, so it has nothing to unmerge.")

    def forward(
        self,
        rows: torch.Tensor,
        expert: torch.Tensor,
        offsets: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The bank's contract: ``rows`` sorted by their ``expert``, ``offsets`` each expert's end row."""
        result = self.base_layer(rows, expert, offsets, valid_mask)
        if self.disable_adapters:
            return result
        compute_dtype = (
            torch.get_autocast_dtype("cuda") if rows.is_cuda and torch.is_autocast_enabled("cuda") else rows.dtype
        )
        for adapter in self.active_adapters:
            if adapter not in self.lora_A:
                continue
            factor_a, factor_b = self.lora_A[adapter].weight, self.lora_B[adapter].weight
            # Keep bf16 operands on CUDA so torch's grouped GEMM runs even when PEFT keeps master factors in fp32.
            operand_dtype = torch.bfloat16 if (rows.is_cuda and compute_dtype == torch.bfloat16) else factor_a.dtype
            dropped = self.lora_dropout[adapter](rows).to(operand_dtype)
            mid = grouped_matmul(dropped, factor_a.to(operand_dtype), offsets, valid_mask)
            delta = grouped_matmul(mid, factor_b.to(operand_dtype), offsets, valid_mask)
            result = result + (self.scaling[adapter] * delta).to(result.dtype)
        return result


def patch_peft_moe_config_conversion() -> None:
    """Keep PEFT's Transformers-v5 MoE config rewriter from turning ``Exl3LinearBank`` module targets into fused
    ``target_parameters`` that an EXL3 MoE replaces with per-projection banks. Idempotent."""
    global _peft_moe_conv_patched
    if _peft_moe_conv_patched:
        return
    original = _peft_transformers_conv._convert_peft_config_moe

    def _convert_unless_exl3_banks(peft_config, model: nn.Module) -> None:
        if any(isinstance(module, Exl3LinearBank) for module in model.modules()):
            return
        original(peft_config, model)

    _peft_transformers_conv._convert_peft_config_moe = _convert_unless_exl3_banks
    _peft_moe_conv_patched = True


patch_peft_moe_config_conversion()


def register_exl3_expert_lora(model: nn.Module, peft_config: object) -> None:
    """Make a LoRA ``peft_config`` wrap ``model``'s stacked EXL3 expert banks in :class:`Exl3LinearBankLora`. A model
    without one, and any other tuner's config, is left alone. Idempotent."""
    patch_peft_moe_config_conversion()
    if isinstance(peft_config, LoraConfig) and any(isinstance(m, Exl3LinearBank) for m in model.modules()):
        peft_config._register_custom_module({Exl3LinearBank: Exl3LinearBankLora})
