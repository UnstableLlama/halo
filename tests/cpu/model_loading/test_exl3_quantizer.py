#!/usr/bin/env python
"""An EXL3 conversion under ``from_pretrained``: every converted linear arrives as ``Exl3Linear`` and the model computes
what its dense twin does, at the run dtype, with the storage untouched."""

import json
import os

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM
from transformers.quantizers.auto import AUTO_QUANTIZATION_CONFIG_MAPPING, AUTO_QUANTIZER_MAPPING

from halo.kernels.exl3.linear import Exl3Linear
from halo.model_loading.exl3_quantizer import EXL3_QUANT_METHOD, Exl3Config, Exl3Quantizer, _build_exl3_experts
from halo.model_loading.quantization_routes import reject_undecodable_quantization
from tests.common.exl3_checkpoints import random_exl3_buffers, write_exl3_twin

_LINEARS = 2 * 7 + 1


def _dense(tie_word_embeddings: bool = False) -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=384,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=tie_word_embeddings,
    )
    return Qwen3ForCausalLM(config).eval()


@pytest.fixture
def twin(tmp_path):
    dense = _dense()
    write_exl3_twin(dense, str(tmp_path))
    return dense, str(tmp_path)


def test_the_quant_method_resolves_to_halos_classes():
    assert AUTO_QUANTIZATION_CONFIG_MAPPING[EXL3_QUANT_METHOD] is Exl3Config
    assert AUTO_QUANTIZER_MAPPING[EXL3_QUANT_METHOD] is Exl3Quantizer
    recorded = {"quant_method": "exl3", "version": "0.0.31", "bits": 3.5}
    assert Exl3Config(**recorded).to_dict() == recorded


@pytest.mark.parametrize(("bitrate", "codebook"), [(3, "mcg"), (2.5, "mul1"), (4, "3inst")])
def test_a_conversion_loads_quantized_and_matches_its_dense_twin(tmp_path, bitrate, codebook):
    dense = _dense()
    write_exl3_twin(dense, str(tmp_path), bitrate=bitrate, codebook=codebook)
    model = AutoModelForCausalLM.from_pretrained(str(tmp_path), dtype=torch.float32).eval()

    quantized = [module for module in model.modules() if isinstance(module, Exl3Linear)]
    assert len(quantized) == _LINEARS and isinstance(model.lm_head, Exl3Linear)
    assert {(module.bits_per_weight, module.codebook) for module in quantized} == {(bitrate, codebook)}
    assert model.is_quantized and model.quantization_method == EXL3_QUANT_METHOD
    assert not any(name.endswith("_proj.weight") or name == "lm_head.weight" for name, _ in model.named_parameters())
    input_ids = torch.randint(0, 384, (2, 9), generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(model(input_ids).logits, dense(input_ids).logits, rtol=2e-3, atol=2e-3)


def test_multi_shard_checkpoint_splitting_buffers_across_shards_loads_exact_codebook(tmp_path):
    """When a linear's ``trellis`` and its ``mul1``/``suh``/``svh`` land in different shards, the header scan must
    assemble all of them rather than silently falling back to ``3inst``."""
    dense = _dense()
    write_exl3_twin(dense, str(tmp_path), bitrate=3, codebook="mul1", num_shards=3)
    model = AutoModelForCausalLM.from_pretrained(str(tmp_path), dtype=torch.float32).eval()

    quantized = [module for module in model.modules() if isinstance(module, Exl3Linear)]
    assert len(quantized) == _LINEARS
    assert {module.codebook for module in quantized} == {"mul1"}
    input_ids = torch.randint(0, 384, (2, 9), generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(model(input_ids).logits, dense(input_ids).logits, rtol=2e-3, atol=2e-3)


def test_bf16_bias_loads_through_exl3_quantizer(tmp_path):
    dense = _dense()
    # Attach a bf16 bias to a linear (like Qwen2.5/Qwen3-VL q/k/v_proj.bias) and convert.
    dense.model.layers[0].self_attn.q_proj = nn.Linear(128, 128, bias=True, dtype=torch.bfloat16)
    write_exl3_twin(dense, str(tmp_path), bitrate=3, codebook="mcg")
    model = AutoModelForCausalLM.from_pretrained(str(tmp_path), dtype=torch.bfloat16).eval()

    q_proj = model.model.layers[0].self_attn.q_proj
    assert isinstance(q_proj, Exl3Linear) and q_proj.bias is not None and q_proj.bias.dtype == torch.bfloat16


def test_quantization_routes_accepts_exl3_checkpoint(twin):
    _, directory = twin
    reject_undecodable_quantization(directory)


def test_clamped_expert_container_is_refused():
    class ClampedExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = 2
            self.hidden_dim = 128
            self.intermediate_dim = 128
            self.act_fn = torch.nn.functional.silu
            self.limit = 7.0
            self.gate_up_proj = nn.Parameter(torch.zeros(2, 256, 128))
            self.down_proj = nn.Parameter(torch.zeros(2, 128, 128))

    experts = {
        idx: {name: random_exl3_buffers(128, 128) for name in ("gate_proj", "up_proj", "down_proj")}
        for idx in range(2)
    }
    with pytest.raises(ValueError, match="limit"):
        _build_exl3_experts("model.layers.0.mlp.experts", ClampedExperts(), experts)


def test_a_load_decodes_no_weight(twin, monkeypatch):
    _, path = twin
    decodes = []
    rotated_weight = Exl3Linear.rotated_weight
    monkeypatch.setattr(
        Exl3Linear, "rotated_weight", lambda self, *args: decodes.append(self) or rotated_weight(self, *args)
    )
    AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    assert not decodes


def test_the_run_dtype_reaches_the_dense_parts_and_leaves_the_fp16_scales(twin):
    _, directory = twin
    model = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.bfloat16)
    stored = load_file(os.path.join(directory, "model.safetensors"))

    assert model.model.embed_tokens.weight.dtype == torch.bfloat16
    for name in ("trellis", "suh", "svh", "mcg"):
        assert torch.equal(getattr(model.lm_head, name), stored[f"lm_head.{name}"])
    assert model.lm_head.dense_dtype == torch.bfloat16 == model.lm_head.weight.dtype
    assert model(torch.zeros(1, 4, dtype=torch.long)).logits.dtype == torch.bfloat16


def test_lora_trains_over_the_loaded_base_and_the_base_does_not_move(twin):
    _, directory = twin
    base = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float32)
    before = {name: buffer.clone() for name, buffer in base.named_buffers() if ".trellis" in name or ".s" in name}
    model = get_peft_model(base, LoraConfig(r=4, target_modules=["q_proj", "v_proj", "down_proj"]))
    input_ids = torch.randint(0, 384, (2, 9), generator=torch.Generator().manual_seed(2))
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-2)

    losses = []
    for _ in range(3):
        loss = model(input_ids=input_ids, labels=input_ids).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append(loss.item())
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    assert len(trainable) == 2 * 3 * 2 and all("lora_" in name for name in trainable)
    assert losses[-1] < losses[0]
    assert all(torch.equal(buffer, before[name]) for name, buffer in base.named_buffers() if name in before)


def test_a_converted_head_drops_the_embedding_tie(tmp_path):
    dense = _dense(tie_word_embeddings=True)
    write_exl3_twin(dense, str(tmp_path))
    model = AutoModelForCausalLM.from_pretrained(str(tmp_path), dtype=torch.float32)

    assert isinstance(model.lm_head, Exl3Linear)
    assert model.config.tie_word_embeddings is False
    assert torch.equal(model.model.embed_tokens.weight, dense.model.embed_tokens.weight)


def test_a_trellis_without_a_linear_is_refused(twin):
    _, directory = twin
    path = os.path.join(directory, "model.safetensors")
    state = load_file(path)
    state["model.layers.0.mlp.experts.0.gate_proj.trellis"] = state["model.layers.0.mlp.gate_proj.trellis"].clone()
    save_file(state, path, metadata={"format": "pt"})
    with pytest.raises(ValueError, match=r"no nn\.Linear in Qwen3ForCausalLM \(first: model\.layers\.0\.mlp\.experts"):
        AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float32)


def test_absent_top_or_backbone_nested_vision_and_mtp_towers_are_skipped(twin):
    dense, directory = twin
    path = os.path.join(directory, "model.safetensors")
    state = load_file(path)
    sample = state["model.layers.0.mlp.gate_proj.trellis"].clone()
    state["model.visual.blocks.0.attn.k_proj.trellis"] = sample
    state["mtp.layers.0.self_attn.q_proj.trellis"] = sample.clone()
    save_file(state, path, metadata={"format": "pt"})

    loaded = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float32).eval()
    ids = torch.randint(0, 384, (2, 7), generator=torch.Generator().manual_seed(5))
    torch.testing.assert_close(loaded(ids).logits, dense(ids).logits, rtol=1e-4, atol=1e-4)


def test_a_declared_conversion_without_a_trellis_is_refused(tmp_path):
    dense = _dense()
    dense.save_pretrained(str(tmp_path))
    config_path = os.path.join(str(tmp_path), "config.json")
    with open(config_path) as handle:
        config = json.load(handle)
    config["quantization_config"] = {"quant_method": "exl3"}
    with open(config_path, "w") as handle:
        json.dump(config, handle)
    with pytest.raises(ValueError, match="stores no trellis tensor"):
        AutoModelForCausalLM.from_pretrained(str(tmp_path), dtype=torch.float32)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
