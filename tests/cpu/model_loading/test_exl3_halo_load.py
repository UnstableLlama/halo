#!/usr/bin/env python
"""An EXL3 conversion through ``load_distributed_model`` and Halo's PEFT build, single process: the base arrives
quantized, only LoRA trains, list-form expert targets reach stacked banks directly, and every unsupported mode or
rollout sync path refuses it loudly."""

import types
from unittest.mock import patch

import pytest
import torch
from peft import LoraConfig
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.configs.script_arguments import ModelArguments
from halo.distributed import rank_uniform_env
from halo.kernels.exl3.linear import Exl3Linear
from halo.kernels.lowp.spec import LowpSpec
from halo.model_loading.exl3_expert_lora import Exl3LinearBankLora
from halo.model_loading.liger.dispatch import sanitize_liger_config
from halo.model_loading.parallel.load_rules import reject_unsupported_exl3_load
from halo.model_loading.parallel.loader import load_distributed_model
from halo.model_loading.parallel.peft_setup import (
    build_peft_config,
    build_peft_model,
    configure_adapter_training,
    split_expert_lora_targets,
)
from halo.trainers.construction.trainer_rules import reject_fsdp_knobs_under_qlora
from halo.trainers.grpo.rollout.adapter_sync import _unadaptable_reasons
from halo.trainers.grpo.rollout.weight_push import _reject_model_state
from tests.common.collective_recorder import recording_rank
from tests.common.exl3_checkpoints import build_tiny_qwen3_moe, write_exl3_twin
from tests.common.goldens.load_collective_trace import cpu_model_builds
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import word_level_tokenizer

_TARGETS = ["q_proj", "v_proj", "down_proj"]
_RUN_ARGS = types.SimpleNamespace(
    gradient_checkpointing=False, bf16=True, unfreeze_layers_patterns=None, freeze_layers_patterns=None
)


def _dense_qwen3() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=384,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=False,
    )
    return Qwen3ForCausalLM(config).eval()


@pytest.fixture
def twin(tmp_path):
    dense = _dense_qwen3()
    write_exl3_twin(dense, str(tmp_path))
    word_level_tokenizer(["a", "b"]).save_pretrained(str(tmp_path))
    return dense, str(tmp_path)


def _halo_load(directory: str, dtype: torch.dtype, **load_kwargs):
    config = make_parallelism_config(world_size=1, gpus_per_node=1, use_grouped_gemm=False)
    with (
        recording_rank(0, 1, 1) as trace,
        cpu_model_builds(trace),
        patch.object(rank_uniform_env, "_env_uniformity_verified", True),
    ):
        return load_distributed_model(
            directory, config, dtype, trust_remote_code=False, attn_implementation="eager", **load_kwargs
        )


def test_halos_loader_keeps_the_base_quantized_and_decodes_no_weight(twin, monkeypatch):
    dense, directory = twin
    decodes = []
    rotated_weight = Exl3Linear.rotated_weight
    monkeypatch.setattr(
        Exl3Linear, "rotated_weight", lambda self, *args: decodes.append(self) or rotated_weight(self, *args)
    )
    model, tokenizer = _halo_load(directory, torch.float32)
    assert not decodes

    quantized = [module for module in model.modules() if isinstance(module, Exl3Linear)]
    assert len(quantized) == 2 * 7 + 1 and model.is_quantized
    assert tokenizer.padding_side == "right"
    input_ids = torch.randint(0, 384, (2, 9), generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(model(input_ids).logits, dense(input_ids).logits, rtol=2e-3, atol=2e-3)


def test_the_peft_build_trains_only_lora_and_leaves_the_dense_parts_at_the_run_dtype(twin):
    dense, directory = twin
    base, _ = _halo_load(directory, torch.bfloat16)
    model, casted = build_peft_model(base, LoraConfig(r=4, target_modules=_TARGETS), _RUN_ARGS)

    assert not casted
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    assert len(trainable) == 2 * 3 * 2 and all("lora_" in name for name in trainable)
    # peft's k-bit preparation would leave the embedding and every norm in fp32.
    assert {p.dtype for name, p in model.named_parameters() if "lora_" not in name} == {torch.bfloat16}
    assert all(module.dense_dtype == torch.bfloat16 for module in model.modules() if isinstance(module, Exl3Linear))

    input_ids = torch.randint(0, 384, (2, 9), generator=torch.Generator().manual_seed(2))
    # lora_B starts at zero, so the wrapped model still computes the base; bf16 against the fp32 twin.
    torch.testing.assert_close(model(input_ids).logits.float(), dense(input_ids).logits, rtol=0.1, atol=0.5)
    model(input_ids=input_ids, labels=input_ids).loss.backward()
    lora_b = [p for name, p in model.named_parameters() if "lora_B" in name]
    assert all(p.grad is not None and p.grad.isfinite().all() for p in lora_b)
    assert any(p.grad.abs().sum() > 0 for p in lora_b)


def test_list_form_expert_targets_wrap_exl3_moe_banks_without_peeling(tmp_path):
    dense = build_tiny_qwen3_moe()
    write_exl3_twin(dense, str(tmp_path))
    word_level_tokenizer(["a", "b"]).save_pretrained(str(tmp_path))
    model_config = ModelArguments(
        model_name_or_path=str(tmp_path),
        use_peft=True,
        lora_r=8,
        lora_alpha=16,
        lora_target_modules=["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
        lora_task_type="CAUSAL_LM",
    )
    with recording_rank(0, 1, 1):
        assert split_expert_lora_targets(model_config) is None
    assert "gate_proj" in model_config.lora_target_modules

    base, _ = _halo_load(str(tmp_path), torch.float32)
    with recording_rank(0, 1, 1):
        peft_config = build_peft_config(base, model_config)
    peft_model, _ = build_peft_model(base, peft_config, _RUN_ARGS)
    bank_loras = [m for m in peft_model.modules() if isinstance(m, Exl3LinearBankLora)]
    assert len(bank_loras) == 2 * 3


def test_an_exl3_base_without_adapters_is_refused(twin):
    _, directory = twin
    model, _ = _halo_load(directory, torch.float32)
    model_config = types.SimpleNamespace(use_peft=False, lora_target_modules=None, lora_target_parameters=None)
    with pytest.raises(ValueError, match=r"EXL3 conversion and no adapter.*use_peft: true"):
        configure_adapter_training(_RUN_ARGS, model, model_config)


def test_liger_disables_flce_on_exl3_config():
    model_config = _dense_qwen3().config
    model_config.quantization_config = {"quant_method": "exl3"}
    sanitized = sanitize_liger_config(
        {"fused_linear_cross_entropy": True}, needs_ep_layers=False, model_config=model_config
    )
    assert sanitized["fused_linear_cross_entropy"] is False


def test_rollout_sync_and_fsdp_knobs_refuse_exl3(twin):
    _, directory = twin
    base, _ = _halo_load(directory, torch.bfloat16)
    peft_model, _ = build_peft_model(base, LoraConfig(r=4, target_modules=_TARGETS), _RUN_ARGS)
    with pytest.raises(ValueError, match="EXL3"):
        _reject_model_state(peft_model, {})

    class _DummyClient:
        ADAPTER_SERVABLE_MODULES = ("q_proj", "v_proj", "down_proj")
        ADAPTER_EXPERT_MODEL_TYPES = frozenset()
        ENGINE_RELEASE = "test"

        @classmethod
        def image_for(cls, model_types):
            return None

    reasons = _unadaptable_reasons(peft_model, make_parallelism_config(world_size=1, gpus_per_node=1), _DummyClient)
    assert any("QLoRA" in r for r in reasons)

    with pytest.raises(ValueError, match="EXL3"):
        reject_fsdp_knobs_under_qlora(make_parallelism_config(world_size=4, gpus_per_node=4, use_hsdp=True))


@pytest.mark.parametrize(
    "parallelism",
    [{"tp_size": 2}, {"pp_size": 2}, {"ep_size": 2}, {"expert_tp_size": 2}],
    ids=lambda parallelism: next(iter(parallelism)),
)
def test_an_exl3_base_is_refused_outside_plain_data_and_context_parallelism(parallelism):
    model_config = types.SimpleNamespace(quantization_config={"quant_method": "exl3"})
    pc = make_parallelism_config(world_size=8, gpus_per_node=4, **parallelism)
    with pytest.raises(ValueError, match=r"EXL3 quantized base.*plain data parallelism or Context Parallelism"):
        reject_unsupported_exl3_load(
            pc, model_config, quantization_config=None, init_from_scratch=False, wraps_experts=False
        )


def test_an_exl3_base_accepts_context_parallelism_and_plain_accelerate_launch():
    model_config = types.SimpleNamespace(quantization_config={"quant_method": "exl3"})
    cp_pc = make_parallelism_config(world_size=4, gpus_per_node=4, cp_size=2)
    reject_unsupported_exl3_load(
        cp_pc, model_config, quantization_config=None, init_from_scratch=False, wraps_experts=False
    )
    dp_pc = make_parallelism_config(world_size=2, gpus_per_node=2)
    with patch("halo.model_loading.parallel.load_rules.is_accelerate_fsdp_launch", return_value=False):
        reject_unsupported_exl3_load(
            dp_pc, model_config, quantization_config=None, init_from_scratch=False, wraps_experts=False
        )


def test_an_exl3_base_is_refused_under_grouped_gemm_bnb_lowp_accelerate_fsdp_and_random_init(twin):
    _, directory = twin
    with pytest.raises(ValueError, match="incompatible with an EXL3 quantized base"):
        _halo_load(directory, torch.float32, init_from_scratch=True, init_seed=0)
    with pytest.raises(ValueError, match="Drop load_in_4bit"):
        _halo_load(directory, torch.float32, quantization_config=object())
    pc = make_parallelism_config(world_size=1, gpus_per_node=1)
    exl3 = types.SimpleNamespace(quantization_config={"quant_method": "exl3"})
    with pytest.raises(ValueError, match="grouped-GEMM MoE loaders"):
        reject_unsupported_exl3_load(pc, exl3, quantization_config=None, init_from_scratch=False, wraps_experts=True)
    with pytest.raises(ValueError, match="Low-precision compute"):
        reject_unsupported_exl3_load(
            make_parallelism_config(world_size=1, gpus_per_node=1, lowp=LowpSpec(precision="fp8")),
            exl3,
            quantization_config=None,
            init_from_scratch=False,
            wraps_experts=False,
        )
    with patch("halo.model_loading.parallel.load_rules.is_accelerate_fsdp_launch", return_value=True):
        with pytest.raises(ValueError, match="Accelerate FSDP"):
            reject_unsupported_exl3_load(
                pc, exl3, quantization_config=None, init_from_scratch=False, wraps_experts=False
            )
    dense = types.SimpleNamespace(quantization_config=None)
    reject_unsupported_exl3_load(pc, dense, quantization_config=None, init_from_scratch=False, wraps_experts=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
