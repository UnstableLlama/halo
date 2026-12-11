"""EXL3 checkpoints under ``from_pretrained``: the ``quant_method: "exl3"`` entry an ExLlamaV3 conversion writes into
``config.json`` selects a quantizer that swaps each converted ``nn.Linear`` for an ``Exl3Linear`` before the weight
loader fills its buffers. Importing this module registers it."""

from __future__ import annotations

import logging
import re

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers.quantizers.auto import AUTO_QUANTIZATION_CONFIG_MAPPING, AUTO_QUANTIZER_MAPPING
from transformers.quantizers.base import HfQuantizer
from transformers.utils.quantization_config import QuantizationConfigMixin

from halo.kernels.exl3.experts import EXPERT_PROJECTION_NAMES, Exl3Experts, Exl3LinearBank, warm_expert_matmul
from halo.kernels.exl3.linear import EXL3_BUFFER_NAMES, Exl3Linear, warm_block_rotation
from halo.kernels.exl3.trellis import warm_trellis_decode
from halo.model_loading.checkpoint_keys import build_key_plan, resolve_model_conversions
from halo.models.kernel_warmups import register_kernel_warmup
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

EXL3_QUANT_METHOD = "exl3"

_TRELLIS_SUFFIX = ".trellis"
# One expert's projection as a conversion stores it: (1) the container, (2) the expert index, (3) the projection.
_EXPERT_PREFIX = re.compile(r"(.+)\.(\d+)\.([^.]+)")
_SAFETENSORS_DTYPES = {
    "I16": torch.int16,
    "I32": torch.int32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
}
# Attributes marking a stacked expert container with clamping, custom GLU or fused biases that plain ``Exl3Experts``
# does not implement.
_UNSUPPORTED_EXPERT_ATTRS = ("limit", "swiglu_limit", "alpha", "gate_up_proj_bias", "down_proj_bias")


class Exl3Config(QuantizationConfigMixin):
    """The conversion's ``config.json`` entry. Only ``quant_method`` selects anything; the version, bitrate and
    whatever else the converter recorded ride along unread."""

    def __init__(self, **recorded):
        recorded.pop("quant_method", None)
        self.quant_method = EXL3_QUANT_METHOD
        self.recorded = recorded

    def to_dict(self) -> dict:
        return {"quant_method": self.quant_method, **self.recorded}


def _meta_placeholder(key: str, shape: list[int], raw_dtype: str) -> torch.Tensor:
    dtype = _SAFETENSORS_DTYPES.get(raw_dtype)
    if dtype is None:
        raise ValueError(
            f"EXL3 tensor {key!r} has unsupported safetensors dtype {raw_dtype!r}; expected one of "
            f"{sorted(_SAFETENSORS_DTYPES)}."
        )
    return torch.empty(shape, dtype=dtype, device="meta")


def _read_exl3_headers(checkpoint_files: list[str]) -> dict[str, dict[str, torch.Tensor]]:
    """Each converted module's tensors as meta-device placeholders, keyed by its checkpoint prefix, scanned across all
    shards so a module split across shard boundaries keeps its codebook marker, scales and bias."""
    headers: dict[str, tuple[list[int], str]] = {}
    trellis_prefixes: list[str] = []
    for shard in checkpoint_files:
        with safe_open(shard, framework="pt") as reader:
            for key in reader.keys():  # noqa: SIM118 - safe_open has .keys() but is not a mapping
                if key.endswith(_TRELLIS_SUFFIX):
                    trellis_prefixes.append(key.removesuffix(_TRELLIS_SUFFIX))
                suffix = key.rpartition(".")[2]
                if suffix in EXL3_BUFFER_NAMES:
                    view = reader.get_slice(key)
                    headers[key] = (view.get_shape(), view.get_dtype())
    modules: dict[str, dict[str, torch.Tensor]] = {}
    for prefix in trellis_prefixes:
        buffers: dict[str, torch.Tensor] = {}
        for name in EXL3_BUFFER_NAMES:
            full_key = f"{prefix}.{name}"
            if full_key in headers:
                shape, raw_dtype = headers[full_key]
                buffers[name] = _meta_placeholder(full_key, shape, raw_dtype)
        modules[prefix] = buffers
    return modules


def _is_ignored_unexpected(model: nn.Module, key: str) -> bool:
    patterns = getattr(model, "_keys_to_ignore_on_load_unexpected", None) or ()
    return any(re.search(pattern, key) for pattern in patterns)


class Exl3Quantizer(HfQuantizer):
    """Loads a converted checkpoint as stored: the base stays frozen in EXL3 form, gradients flow through it."""

    requires_calibration = False
    requires_parameters_quantization = False

    def __init__(self, quantization_config: QuantizationConfigMixin, **kwargs):
        super().__init__(quantization_config, **kwargs)
        self._run_dtype: torch.dtype | None = None

    @property
    def is_trainable(self) -> bool:
        return True

    def is_serializable(self, **kwargs) -> bool:
        return False

    def update_dtype(self, dtype: torch.dtype) -> torch.dtype:
        self._run_dtype = dtype
        return dtype

    def _process_model_before_weight_loading(self, model, checkpoint_files=None, **kwargs):
        if not checkpoint_files:
            raise ValueError("An EXL3 load needs its safetensors shards: the converted layers are read off them.")
        converted = _read_exl3_headers(list(checkpoint_files))
        if not converted:
            raise ValueError(
                f"{model.config.name_or_path or 'The checkpoint'} declares quant_method {EXL3_QUANT_METHOD!r} but "
                f"stores no trellis tensor."
            )
        # Planned as the dense key each module replaced, so a family's renames carry the module to its live name.
        plan = build_key_plan(
            (f"{prefix}.weight" for prefix in converted),
            model.state_dict().keys(),
            resolve_model_conversions(model, add_legacy=True),
            getattr(model, "base_model_prefix", None),
        )
        modules = dict(model.named_modules())
        replaced: set[str] = set()
        banks: dict[str, dict[int, dict[str, dict[str, torch.Tensor]]]] = {}
        unplaced: list[str] = []
        for prefix, buffers in converted.items():
            renamed = plan.renamed_by_key.get(f"{prefix}.weight", "").removesuffix(".weight")
            linear = modules.get(renamed)
            if isinstance(linear, nn.Linear):
                model.set_submodule(renamed, Exl3Linear(linear.in_features, linear.out_features, buffers))
                replaced.add(renamed)
                continue
            expert = _EXPERT_PREFIX.fullmatch(renamed) or _EXPERT_PREFIX.fullmatch(prefix)
            if expert and _is_stacked_expert_bank(modules.get(expert[1])):
                banks.setdefault(expert[1], {}).setdefault(int(expert[2]), {})[expert[3]] = buffers
            elif _is_ignored_unexpected(model, f"{prefix}{_TRELLIS_SUFFIX}"):
                continue
            else:
                unplaced.append(prefix)
        if unplaced:
            raise ValueError(
                f"{len(unplaced)} EXL3 tensor(s) have no nn.Linear in {type(model).__name__} (first: "
                f"{sorted(unplaced)[0]}) and are not an expert of a stacked expert container. A projection the "
                f"converter splits out of a fused one is not loadable."
            )
        for name, experts in banks.items():
            model.set_submodule(name, _build_exl3_experts(name, modules[name], experts))
        _drop_ties_to(model, replaced)
        if is_global_main_process():
            logger.info(f"EXL3: {len(banks)} expert banks and {len(replaced)} linears stay quantized")
        # transformers' post-load init pass would read `.weight` of an unmarked linear: a full decode, discarded.
        for module in model.modules():
            if isinstance(module, Exl3Linear):
                module._is_hf_initialized = True
        register_kernel_warmup(warm_exl3_kernels)

    def _process_model_after_weight_loading(self, model, **kwargs):
        for module in model.modules():
            if isinstance(module, Exl3Linear):
                module.dense_dtype = self._run_dtype or model.dtype
        banks = [module for module in model.modules() if isinstance(module, Exl3Experts)]
        if banks:
            stacked = sum(bank.stack_experts() for bank in banks)
            if is_global_main_process():
                logger.info(f"EXL3: {stacked} of {len(banks)} expert banks run stacked")
        return model


def _is_stacked_expert_bank(module: nn.Module | None) -> bool:
    """Whether ``module`` holds routed experts the Transformers v5 way: fused gate/up and down as 3-D parameters."""
    return all(isinstance(getattr(module, name, None), nn.Parameter) for name in ("gate_up_proj", "down_proj"))


def _build_exl3_experts(
    name: str, container: nn.Module, experts: dict[int, dict[str, dict[str, torch.Tensor]]]
) -> Exl3Experts:
    """The stand-in for ``container`` over the per-expert tensors found for it. Raises unless ``container`` uses
    plain ``act_fn(gate) * up`` GLU and every expert carries one complete (gate, up, down) set under a single
    naming."""
    unsupported_attrs = [attr for attr in _UNSUPPORTED_EXPERT_ATTRS if getattr(container, attr, None) is not None]
    if unsupported_attrs:
        raise ValueError(
            f"{name} ({type(container).__name__}) carries {unsupported_attrs}, which Exl3Experts does not implement "
            f"(clamped or custom GLU / fused expert biases): loading it as Exl3Experts would silently change the "
            f"layer's math."
        )
    missing_attrs = [
        attr for attr in ("num_experts", "hidden_dim", "intermediate_dim", "act_fn") if not hasattr(container, attr)
    ]
    if missing_attrs:
        raise ValueError(f"{name} ({type(container).__name__}) lacks {missing_attrs} required to build Exl3Experts.")
    found = {projection for projections in experts.values() for projection in projections}
    names = next((names for names in EXPERT_PROJECTION_NAMES if set(names) == found), None)
    if names is None:
        raise ValueError(
            f"{name}: the EXL3 expert projections {sorted(found)} are not one (gate, up, down) set of "
            f"EXPERT_PROJECTION_NAMES {EXPERT_PROJECTION_NAMES}."
        )
    incomplete = [
        expert_idx for expert_idx in range(container.num_experts) if set(experts.get(expert_idx, ())) != set(names)
    ]
    if incomplete or len(experts) != container.num_experts:
        raise ValueError(
            f"{name}: the checkpoint stores EXL3 experts {sorted(experts)} for a container of "
            f"{container.num_experts}, and experts {incomplete} lack one of {names}. A bank loads quantized whole "
            f"or not at all."
        )
    return Exl3Experts(
        container.hidden_dim,
        container.intermediate_dim,
        container.act_fn,
        names,
        [experts[expert_idx] for expert_idx in range(container.num_experts)],
    )


def _drop_ties_to(model: nn.Module, replaced: set[str]) -> None:
    """A converted output layer no longer shares the embedding's tensor: forget the tie the config derived."""
    tied = getattr(model, "all_tied_weights_keys", None) or {}
    stale = [key for key, source in tied.items() if {key.rpartition(".")[0], source.rpartition(".")[0]} & replaced]
    if not stale:
        return
    for key in stale:
        del tied[key]
    for config in (model.config, model.config.get_text_config()):
        if getattr(config, "tie_word_embeddings", False):
            config.tie_word_embeddings = False


def is_exl3_config(model_config) -> bool:
    """Whether the checkpoint's own ``config.json`` names an EXL3 conversion."""
    declared = getattr(model_config, "quantization_config", None)
    if isinstance(declared, QuantizationConfigMixin):
        declared = declared.to_dict()
    return isinstance(declared, dict) and declared.get("quant_method") == EXL3_QUANT_METHOD


def has_exl3_layers(model: nn.Module) -> bool:
    """Whether ``model`` holds any EXL3 quantized linear or stacked expert bank."""
    return any(isinstance(module, (Exl3Linear, Exl3LinearBank)) for module in model.modules())


def warm_exl3_kernels(model: nn.Module) -> None:
    """Compile the trellis decode and fused block rotations on each CUDA device holding one of ``model``'s EXL3
    layers, and load the grouped GEMM where a stacked expert bank sits. Rank-local."""
    quantized = [module for module in model.modules() if isinstance(module, (Exl3Linear, Exl3LinearBank))]
    bank_devices = {bank.trellis.device for bank in quantized if isinstance(bank, Exl3LinearBank)}
    for device in sorted({module.trellis.device for module in quantized}, key=str):
        warm_trellis_decode(device)
        warm_block_rotation(device, with_expert_banks=device in bank_devices)
    for device in sorted(bank_devices, key=str):
        warm_expert_matmul(device)


def register_exl3_quantizer() -> None:
    """Make ``quant_method: "exl3"`` resolve to this module's classes, replacing another package's registration."""
    AUTO_QUANTIZATION_CONFIG_MAPPING[EXL3_QUANT_METHOD] = Exl3Config
    AUTO_QUANTIZER_MAPPING[EXL3_QUANT_METHOD] = Exl3Quantizer


register_exl3_quantizer()
