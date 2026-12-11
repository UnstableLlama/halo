#!/usr/bin/env python
"""LoRA over an EXL3 MoE on two real GPUs. Every rank holds a whole quantized base, so the run skips FSDP2 and
takes the gradient sync a bitsandbytes QLoRA base takes: each rank keeps every adapter whole and the trainer averages
their gradients once a step.

The run trains a tiny EXL3 Gemma 4 through the production adapter path and checks: the sync ran with no FSDP2 or DDP
wrap, one sweep per optimizer step, every layer stayed quantized, the bank factors stayed whole and identical across
ranks, and every adapter moved. The saved adapter then comes back through the resume seam onto zeroed live adapters,
stacked factors included.

One mid-run step's averaged gradient is then held to a reference taken from a second copy of the model. Rank 0 gives
it the adapters that step read and runs both ranks' batches alone. Rank 0's own gradient must miss that reference, or
the comparison shows nothing.

Run with 2 GPUs:
    torchrun --nproc_per_node=2 tests/gpu/trainers/lora/test_exl3_bank_lora_grad_sync.py
"""

import os
import shutil
from unittest.mock import patch

import torch
import torch.distributed as dist
from safetensors.torch import load_file
from torch.distributed.tensor import DTensor
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoTokenizer
from trl import SFTConfig

from halo.checkpoint.format import ADAPTER_SAFETENSORS_FILE
from halo.distributed.grad_reduce import reduce_grads_bucketed
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.exl3.experts import Exl3LinearBank
from halo.kernels.exl3.linear import Exl3Linear
from halo.model_loading.exl3_expert_lora import Exl3LinearBankLora
from halo.model_loading.parallel.peft_setup import build_peft_model
from halo.runtime.collectives import barrier
from tests.common.adapters import check_adapters_moved, load_peft_model, snapshot_adapters, unwrap
from tests.common.datasets import create_sft_dataset
from tests.common.distributed import max_abs_diff_across, shared_output_dir, shared_scratch_dir
from tests.common.exl3_checkpoints import write_exl3_twin
from tests.common.gradient_reference import RecordingSFTTrainer, ReferenceStep, one_rank_reference
from tests.common.harness import gpu_test_main
from tests.common.lora_sft_modes import WORLD_SIZE, _adapter_restore_checks
from tests.common.models import QWEN3_0_6B
from tests.common.rank_log import log
from tests.common.sft_collator import build_sft_collator
from tests.common.sft_modes import BASE_SFT_ARGS
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.common.training_checks import training_run_checks

STEPS = 5
# Past the first update, so the bank factors' second halves have left zero and every factor carries a gradient.
REFERENCE_STEP = 3
SEED = 42
NUM_SAMPLES = 32
BATCH_SIZE = 2
MAX_LENGTH = 128
LEARNING_RATE = 1e-3
# List-form targets reach both attention and stacked EXL3 expert banks directly.
TARGETS = ["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"]
GRAD_TOLERANCE = 1e-3
MIN_OWN_GRADIENT_GAP = 0.1
# Rounding of the rank mean the trainer logs.
LOGGED_LOSS_TOLERANCE = 1e-3


class _RecordingTrainer(RecordingSFTTrainer):
    recorded_steps = (REFERENCE_STEP,)


def _shared_exl3_twin(ctx, tokenizer) -> str:
    """COLLECTIVE: rank 0 writes a tiny Gemma 4 as an EXL3 conversion would store it; every rank waits."""
    path = shared_scratch_dir("exl3_bank_lora_grad_sync")
    if ctx.rank == 0:
        shutil.rmtree(path, ignore_errors=True)
        os.makedirs(path)
        ctx.on_teardown(lambda: shutil.rmtree(path, ignore_errors=True))
        torch.manual_seed(SEED)
        write_exl3_twin(tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"], tokenizer), path)
        tokenizer.save_pretrained(path)
    ctx.barrier()
    return path


def _load(path: str):
    return load_peft_model(
        "lora",
        ParallelismConfig(use_grouped_gemm=False),
        model_name=path,
        attn_implementation="sdpa",
        use_liger_kernel=False,
        lora_target_modules=TARGETS,
        dtype=torch.float32,
    )


def _bank_factors(model) -> list[torch.nn.Parameter]:
    return [
        factor.weight
        for module in model.modules()
        if isinstance(module, Exl3LinearBankLora)
        for factor in (module.lora_A["default"], module.lora_B["default"])
    ]


@gpu_test_main(exact_world_size=WORLD_SIZE, prefix="exl3_bank_lora_grad_sync")
def run(ctx):
    tokenizer = AutoTokenizer.from_pretrained(QWEN3_0_6B)
    path = _shared_exl3_twin(ctx, tokenizer)
    model, _, peft_config = _load(path)
    pc = ParallelismConfig(use_grouped_gemm=False)
    quantized = sum(isinstance(module, (Exl3Linear, Exl3LinearBank)) for module in model.modules())
    log(f"  Loaded {type(model).__name__}: {quantized} quantized layers and banks")
    config = SFTConfig(
        output_dir=os.path.join(ctx.output_dir, "out"),
        **{
            **BASE_SFT_ARGS,
            # A tiny random model's bf16 gradient sits 30% off its fp32 one, one rank or two, so bf16 holds nothing
            # to a tight bar here.
            "bf16": False,
            "per_device_train_batch_size": BATCH_SIZE,
            "max_steps": STEPS,
            "max_length": MAX_LENGTH,
            "learning_rate": LEARNING_RATE,
            # No clip scaling, so the reduced gradient reads as the reference does.
            "max_grad_norm": 0.0,
        },
    )
    trainer = _RecordingTrainer(
        model=model,
        args=config,
        train_dataset=create_sft_dataset(NUM_SAMPLES, tokenizer, seed=SEED),
        processing_class=tokenizer,
        parallelism_config=pc,
        data_collator=build_sft_collator(tokenizer, config, model.config, pc),
        peft_config=peft_config,
    )
    peft_model = unwrap(trainer.model)
    step = ReferenceStep(peft_model, REFERENCE_STEP)
    trainer.add_callback(step)
    before = snapshot_adapters(peft_model, expert_lora=False)
    barrier()
    with patch(
        "halo.trainers.parallelism.grad_sync.reduce_grads_bucketed", wraps=reduce_grads_bucketed
    ) as counted_sweep:
        train_result = trainer.train()

    checks = training_run_checks(train_result, trainer, STEPS, grad_norms=True)
    bank_factors = _bank_factors(peft_model)
    still_quantized = sum(isinstance(module, (Exl3Linear, Exl3LinearBank)) for module in peft_model.modules())
    max_param_diff = max_abs_diff_across(param.data for param in peft_model.parameters() if param.is_floating_point())
    checks |= {
        "gradient_sync_installed": trainer._qlora_grad_sync,
        "no_fsdp2_wrap": not trainer._fsdp_wrapped,
        "no_ddp_wrap": not isinstance(trainer.model_wrapped, DistributedDataParallel),
        "one_sweep_per_optimizer_step": counted_sweep.call_count == STEPS,
        "floating_params_identical_across_ranks": max_param_diff == 0.0,
        "every_layer_stayed_quantized": quantized > 0 and still_quantized == quantized,
        "bank_factors_whole": bool(bank_factors) and not any(isinstance(f.data, DTensor) for f in bank_factors),
    }
    moved, why = check_adapters_moved(before, snapshot_adapters(peft_model, expert_lora=False), require_all=True)
    log(f"  Every adapter moved: {moved} ({why})")
    checks["every_adapter_moved"] = moved

    batches = [None] * WORLD_SIZE
    dist.all_gather_object(batches, trainer.recorded[REFERENCE_STEP])
    reference_base, _, reference_peft_config = _load(path)
    verdict = [None]
    if ctx.rank == 0:
        reference_model, _ = build_peft_model(reference_base, reference_peft_config, config)
        verdict[0] = one_rank_reference(trainer, reference_model, step, batches)
    dist.broadcast_object_list(verdict, src=0)
    metrics = verdict[0]
    log(f"  Reference: {metrics}")
    checks |= {
        "reference_reproduces_the_logged_loss": abs(metrics["reference_loss"] - metrics["logged_loss"])
        <= LOGGED_LOSS_TOLERANCE,
        "reduced_gradient_matches_one_rank_reference": metrics["synced_vs_reference"] <= GRAD_TOLERANCE,
        "own_gradient_misses_the_reference": metrics["own_vs_reference"] >= MIN_OWN_GRADIENT_GAP,
    }
    # Last: it zeroes the live adapters before it restores them.
    save_dir = shared_output_dir(ctx)
    trainer.save_model(save_dir)
    barrier()
    checks |= _adapter_restore_checks(trainer, save_dir)
    if ctx.rank == 0:
        saved = load_file(os.path.join(save_dir, ADAPTER_SAFETENSORS_FILE))
        checks["stacked_factors_saved_whole"] = sum(tensor.dim() == 3 for tensor in saved.values()) == len(
            bank_factors
        )
    trainer.cleanup_ep()
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
