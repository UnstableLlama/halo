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

from halo.kernels.exl3.experts import (
    EXPERT_PROJECTION_NAMES,
    Exl3Experts,
    Exl3LinearBank,
    clamped_swiglu_gate,
    warm_expert_matmul,
)
from halo.kernels.exl3.linear import EXL3_BUFFER_NAMES, Exl3Linear, warm_block_rotation
from halo.kernels.exl3.trellis import warm_trellis_decode
from halo.model_loading.checkpoint_keys import build_key_plan, is_expert_bank_merge, resolve_model_conversions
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
# Attributes marking a stacked expert container with clamping, custom GLU or fused biases outside the exact
# GPT-OSS clamped-SwiGLU pattern that ``Exl3Experts`` implements.
_UNSUPPORTED_EXPERT_ATTRS = ("limit", "swiglu_limit", "alpha", "gate_up_proj_bias", "down_proj_bias")
# Top-level non-text tower roots a composite EXL3 checkpoint carries that a text-only class intentionally drops.
_NON_TEXT_TOWER_ROOTS = frozenset(
    {
        "vision_model",
        "vision_tower",
        "visual",
        "multi_modal_projector",
        "mlp1",
        "audio_tower",
        "sound_encoder",
        "sound_projection",
        "mtp",
    }
)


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


def _is_absent_sibling_tower(model: nn.Module, prefix: str) -> bool:
    """Whether ``prefix`` sits under a vision/audio/MTP tower that ``model`` (e.g. a text-only load of a composite
    EXL3 checkpoint, rooted at ``visual.*`` or ``model.visual.*``) does not carry."""
    current: nn.Module | None = model
    for part in prefix.split(".")[:2]:
        if current is None:
            break
        if part in _NON_TEXT_TOWER_ROOTS and part not in current._modules:
            return True
        current = current._modules.get(part)
    return False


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
        # Planned as the dense key each module replaced, so a family's renames carry the module to its live name while
        # per-expert bank merges stay unmerged so each expert linear routes to its container.
        conversions = [c for c in resolve_model_conversions(model, add_legacy=True) if not is_expert_bank_merge(c)]
        plan = build_key_plan(
            (f"{prefix}.weight" for prefix in converted),
            model.state_dict().keys(),
            conversions,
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
            elif _is_ignored_unexpected(model, f"{prefix}{_TRELLIS_SUFFIX}") or _is_absent_sibling_tower(
                model, prefix
            ):
                continue
            else:
                unplaced.append(prefix)
        if unplaced:
            raise ValueError(
                f"{len(unplaced)} EXL3 tensor(s) have no nn.Linear in {type(model).__name__} (first: "
                f"{sorted(unplaced)[0]}) and are not an expert of a stacked expert container. A projection the "
                f"converter splits out of a fused one is not loadable."
            )
        if not replaced and not banks:
            raise ValueError(
                f"{model.config.name_or_path or 'The checkpoint'} stores {len(converted)} EXL3 tensor(s), none of "
                f"which maps onto {type(model).__name__}."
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
    """Whether ``module`` holds routed experts the Transformers v5 way: 3-D ``(gate_up_proj, down_proj)`` for a GLU
    bank or 3-D ``(up_proj, down_proj)`` for a gateless MLP bank."""
    down = getattr(module, "down_proj", None)
    if not (isinstance(down, nn.Parameter) and down.dim() == 3):
        return False
    return any(
        isinstance(param, nn.Parameter) and param.dim() == 3
        for param in (getattr(module, "gate_up_proj", None), getattr(module, "up_proj", None))
    )


def _is_clamped_swiglu_container(container: nn.Module) -> bool:
    """Whether ``container`` is GPT-OSS's clamped SwiGLU expert bank (``alpha`` + ``limit``, no ``act_fn``)."""
    return (
        isinstance(getattr(container, "gate_up_proj", None), nn.Parameter)
        and getattr(container, "alpha", None) is not None
        and getattr(container, "limit", None) is not None
        and getattr(container, "act_fn", None) is None
        and getattr(container, "swiglu_limit", None) is None
    )


def _build_exl3_experts(
    name: str, container: nn.Module, experts: dict[int, dict[str, dict[str, torch.Tensor]]]
) -> Exl3Experts:
    """The stand-in for ``container`` over the per-expert tensors found for it. Supports plain ``act_fn(gate) * up``
    GLU banks, GPT-OSS clamped SwiGLU banks (with per-expert biases), and gateless ``act_fn(up)`` MLP banks
    (Nemotron-H); refuses any other custom gate or incomplete bank."""
    clamped_swiglu = _is_clamped_swiglu_container(container)
    gateless_mlp = (
        isinstance(getattr(container, "up_proj", None), nn.Parameter)
        and getattr(container, "gate_up_proj", None) is None
    )
    if not clamped_swiglu:
        unsupported_attrs = [attr for attr in _UNSUPPORTED_EXPERT_ATTRS if getattr(container, attr, None) is not None]
        act_obj = getattr(container, "act_fn", None)
        custom_act = [attr for attr in ("gate_softcap", "up_softcap", "limit", "alpha") if hasattr(act_obj, attr)]
        if unsupported_attrs or custom_act:
            markers = [*unsupported_attrs, *(f"act_fn.{attr}" for attr in custom_act)]
            raise ValueError(
                f"{name} ({type(container).__name__}) carries {markers}, which Exl3Experts does not implement "
                f"(clamped or custom GLU / fused expert biases): loading it as Exl3Experts would silently change the "
                f"layer's math."
            )

    if clamped_swiglu:
        required = ("num_experts", "hidden_size", "intermediate_size", "alpha", "limit")
        if missing := [attr for attr in required if not hasattr(container, attr)]:
            raise ValueError(f"{name} ({type(container).__name__}) lacks {missing} required to build Exl3Experts.")
        hidden_dim, intermediate_dim = container.hidden_size, container.intermediate_size
        act_fn = None
        gate_fn = clamped_swiglu_gate(float(container.alpha), float(container.limit))
        expected_projs = 3
    elif gateless_mlp:
        if missing := [attr for attr in ("num_experts", "act_fn") if not hasattr(container, attr)]:
            raise ValueError(f"{name} ({type(container).__name__}) lacks {missing} required to build Exl3Experts.")
        # Read input/intermediate widths off the 3-D parameter so latent-projected banks (Nemotron-H) get latent_size.
        intermediate_dim, hidden_dim = container.up_proj.shape[1], container.up_proj.shape[2]
        if tuple(container.down_proj.shape) != (container.num_experts, hidden_dim, intermediate_dim):
            raise ValueError(
                f"{name} ({type(container).__name__}) has down_proj shape {tuple(container.down_proj.shape)}, "
                f"expected {(container.num_experts, hidden_dim, intermediate_dim)}."
            )
        act_fn, gate_fn = container.act_fn, None
        expected_projs = 2
    else:
        required = ("num_experts", "hidden_dim", "intermediate_dim", "act_fn")
        if missing := [attr for attr in required if not hasattr(container, attr)]:
            raise ValueError(f"{name} ({type(container).__name__}) lacks {missing} required to build Exl3Experts.")
        hidden_dim, intermediate_dim = container.hidden_dim, container.intermediate_dim
        act_fn, gate_fn = container.act_fn, None
        expected_projs = 3

    found = {projection for projections in experts.values() for projection in projections}
    candidates = tuple(names for names in EXPERT_PROJECTION_NAMES if len(names) == expected_projs)
    names = next((names for names in candidates if set(names) == found), None)
    if names is None:
        role = "(gate, up, down)" if expected_projs == 3 else "(up, down)"
        raise ValueError(
            f"{name}: the EXL3 expert projections {sorted(found)} are not one {role} set of {candidates}."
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
    if getattr(container, "down_proj_bias", None) is not None:
        missing_bias = [
            f"{expert_idx}.{proj}"
            for expert_idx in range(container.num_experts)
            for proj in names
            if "bias" not in experts[expert_idx][proj]
        ]
        if missing_bias:
            raise ValueError(
                f"{name} ({type(container).__name__}) expects expert biases, but EXL3 tensors lack bias on "
                f"{missing_bias[:4]}."
            )
    return Exl3Experts(
        hidden_dim,
        intermediate_dim,
        act_fn,
        names,
        [experts[expert_idx] for expert_idx in range(container.num_experts)],
        gate_fn=gate_fn,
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
