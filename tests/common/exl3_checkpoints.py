"""Synthetic EXL3 storage for the CPU tier: any bit pattern is a valid trellis, so a random one stands in for a
conversion, and the dense weight it decodes to is the reference a quantized layer or model is held to."""

import json
import os

import torch
import torch.nn as nn
from safetensors.torch import save_file
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from halo.kernels.exl3.linear import ROTATION_BLOCK, Exl3Linear
from halo.kernels.exl3.trellis import TILE_SIDE
from halo.model_loading import exl3_quantizer  # noqa: F401  a twin written here loads only once this is registered

# The marker tensors ExLlamaV3 stores beside a trellis to name its codebook: the multiplier, as int32.
CODEBOOK_MARKERS = {"3inst": {}, "mcg": {"mcg": 0xCBAC1FED - (1 << 32)}, "mul1": {"mul1": 0x83DCD12D - (1 << 32)}}

TINY_MOE_LAYERS = 2
TINY_MOE_EXPERTS = 4


def build_tiny_qwen3_moe() -> Qwen3MoeForCausalLM:
    """Tiny Qwen3-MoE whose ``moe_intermediate_size`` is off the rotation block (every expert projection pads one
    side), shared by EXL3 MoE CPU tests."""
    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size=384,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=72,
        num_hidden_layers=TINY_MOE_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=TINY_MOE_EXPERTS,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        tie_word_embeddings=False,
    )
    return Qwen3MoeForCausalLM(config).eval()


def random_exl3_buffers(
    in_features: int,
    out_features: int,
    *,
    bitrate: float = 3,
    codebook: str = "mcg",
    bias: bool = False,
    bias_dtype: torch.dtype = torch.float16,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """The tensors of one converted linear, each side padded to the rotation block as the converter pads it."""
    generator = torch.Generator().manual_seed(seed)
    padded_in, padded_out = (
        -(-features // ROTATION_BLOCK) * ROTATION_BLOCK for features in (in_features, out_features)
    )
    buffers = {
        "trellis": torch.randint(
            -(1 << 15),
            1 << 15,
            (padded_in // TILE_SIDE, padded_out // TILE_SIDE, int(TILE_SIDE * bitrate)),
            dtype=torch.int16,
            generator=generator,
        ),
        # Small input scales keep a random model's activations in range; the signs are what a conversion varies.
        "suh": (torch.randn(padded_in, generator=generator) * 0.05).half(),
        "svh": torch.randn(padded_out, generator=generator).half(),
    }
    if bias:
        buffers["bias"] = torch.randn(out_features, generator=generator).to(bias_dtype)
    buffers.update(
        {name: torch.tensor(value, dtype=torch.int32) for name, value in CODEBOOK_MARKERS[codebook].items()}
    )
    return buffers


def write_exl3_twin(
    dense: nn.Module,
    directory: str,
    *,
    bitrate: float = 3,
    codebook: str = "mcg",
    expert_projections: tuple[str, str, str] = ("gate_proj", "up_proj", "down_proj"),
    num_shards: int = 1,
) -> None:
    """Write ``dense`` to ``directory`` as an EXL3 conversion would store it, every ``nn.Linear`` and every expert of
    a stacked expert container quantized (one linear per expert and ``expert_projections`` name, gate/up/down), and
    overwrite those weights in ``dense`` with what the stored trellises decode to. ``num_shards > 1`` stripes keys
    across multiple safetensors shards so modules intentionally split across shard boundaries."""
    state = dense.state_dict()
    for seed, (name, module) in enumerate(list(dense.named_modules())):
        if isinstance(getattr(module, "gate_up_proj", None), nn.Parameter):
            _write_expert_bank(state, name, module, expert_projections, bitrate, codebook, seed)
        elif (
            isinstance(getattr(module, "up_proj", None), nn.Parameter)
            and isinstance(getattr(module, "down_proj", None), nn.Parameter)
            and module.up_proj.dim() == 3
        ):
            _write_gateless_expert_bank(state, name, module, bitrate, codebook, seed)
        if not isinstance(module, nn.Linear):
            continue
        quantized = Exl3Linear(
            module.in_features,
            module.out_features,
            random_exl3_buffers(
                module.in_features,
                module.out_features,
                bitrate=bitrate,
                codebook=codebook,
                bias=module.bias is not None,
                bias_dtype=module.bias.dtype if module.bias is not None else torch.float16,
                seed=seed,
            ),
        )
        quantized.dense_dtype = module.weight.dtype
        with torch.no_grad():
            module.weight.copy_(quantized.weight)
            if module.bias is not None:
                module.bias.copy_(quantized.bias)
        del state[f"{name}.weight"]
        if module.bias is not None:
            del state[f"{name}.bias"]
        state.update({f"{name}.{key}": value for key, value in quantized.state_dict().items()})
    if num_shards <= 1:
        save_file(state, os.path.join(directory, "model.safetensors"), metadata={"format": "pt"})
    else:
        shards = [{} for _ in range(num_shards)]
        weight_map = {}
        for idx, (key, tensor) in enumerate(sorted(state.items())):
            shard_idx = idx % num_shards
            shard_name = f"model-{shard_idx + 1:05d}-of-{num_shards:05d}.safetensors"
            shards[shard_idx][key] = tensor
            weight_map[key] = shard_name
        for shard_idx, tensors in enumerate(shards):
            shard_name = f"model-{shard_idx + 1:05d}-of-{num_shards:05d}.safetensors"
            save_file(tensors, os.path.join(directory, shard_name), metadata={"format": "pt"})
        with open(os.path.join(directory, "model.safetensors.index.json"), "w") as handle:
            json.dump({"metadata": {}, "weight_map": weight_map}, handle)
    config = dense.config.to_dict()
    config["quantization_config"] = {"quant_method": "exl3", "version": "0.0.0", "bits": float(bitrate)}
    with open(os.path.join(directory, "config.json"), "w") as handle:
        json.dump(config, handle)


def _write_expert_bank(
    state: dict[str, torch.Tensor],
    name: str,
    container: nn.Module,
    expert_projections: tuple[str, str, str],
    bitrate: float,
    codebook: str,
    seed: int,
) -> None:
    """Replace the container's stacked GLU parameters in ``state`` with per-expert EXL3 tensors. Handles both standard
    ``F.linear`` ``[E, 2M, H]`` banks and GPT-OSS interleaved matmul ``[E, H, 2M]`` banks with biases."""
    interleaved = getattr(container, "down_proj_bias", None) is not None
    if interleaved:
        hidden, intermediate = container.hidden_size, container.intermediate_size
    else:
        hidden, intermediate = container.hidden_dim, container.intermediate_dim
    shapes = ((hidden, intermediate), (hidden, intermediate), (intermediate, hidden))
    for expert_idx in range(container.num_experts):
        decoded = []
        biases = []
        for position, (projection, (in_features, out_features)) in enumerate(
            zip(expert_projections, shapes, strict=True)
        ):
            quantized = Exl3Linear(
                in_features,
                out_features,
                random_exl3_buffers(
                    in_features,
                    out_features,
                    bitrate=bitrate,
                    codebook=codebook,
                    bias=interleaved,
                    bias_dtype=container.down_proj.dtype,
                    seed=1000 * (seed + 1) + 3 * expert_idx + position,
                ),
            )
            quantized.dense_dtype = container.down_proj.dtype
            decoded.append(quantized.weight)
            if interleaved:
                biases.append(quantized.bias)
            prefix = f"{name}.{expert_idx}.{projection}"
            state.update({f"{prefix}.{key}": value for key, value in quantized.state_dict().items()})
        with torch.no_grad():
            if interleaved:
                container.gate_up_proj[expert_idx, :, 0::2].copy_(decoded[0].T)
                container.gate_up_proj[expert_idx, :, 1::2].copy_(decoded[1].T)
                container.down_proj[expert_idx].copy_(decoded[2].T)
                container.gate_up_proj_bias[expert_idx, 0::2].copy_(biases[0])
                container.gate_up_proj_bias[expert_idx, 1::2].copy_(biases[1])
                container.down_proj_bias[expert_idx].copy_(biases[2])
            else:
                container.gate_up_proj[expert_idx].copy_(torch.cat(decoded[:2], dim=0))
                container.down_proj[expert_idx].copy_(decoded[2])
    del state[f"{name}.gate_up_proj"], state[f"{name}.down_proj"]
    if interleaved:
        del state[f"{name}.gate_up_proj_bias"], state[f"{name}.down_proj_bias"]


def _write_gateless_expert_bank(
    state: dict[str, torch.Tensor],
    name: str,
    container: nn.Module,
    bitrate: float,
    codebook: str,
    seed: int,
) -> None:
    """Replace a gateless 2-projection expert container's ``[E, M, D_in]`` / ``[E, D_in, M]`` parameters (Nemotron-H)
    with per-expert EXL3 tensors."""
    intermediate, hidden = container.up_proj.shape[1], container.up_proj.shape[2]
    shapes = (("up_proj", hidden, intermediate), ("down_proj", intermediate, hidden))
    for expert_idx in range(container.num_experts):
        decoded = []
        for position, (projection, in_features, out_features) in enumerate(shapes):
            quantized = Exl3Linear(
                in_features,
                out_features,
                random_exl3_buffers(
                    in_features,
                    out_features,
                    bitrate=bitrate,
                    codebook=codebook,
                    seed=1000 * (seed + 1) + 2 * expert_idx + position,
                ),
            )
            quantized.dense_dtype = container.down_proj.dtype
            decoded.append(quantized.weight)
            prefix = f"{name}.{expert_idx}.{projection}"
            state.update({f"{prefix}.{key}": value for key, value in quantized.state_dict().items()})
        with torch.no_grad():
            container.up_proj[expert_idx].copy_(decoded[0])
            container.down_proj[expert_idx].copy_(decoded[1])
    del state[f"{name}.up_proj"], state[f"{name}.down_proj"]
