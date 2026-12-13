"""100-step multi-bitrate QLoRA sweep (MoE and Dense) over UltraChat 200K or Semancy v1.

Compares EXL3 across continuous fractional bitrates (2.0–8.0 bpw) against BitsAndBytes 4-bit NF4, BitsAndBytes 8-bit,
and unquantized BF16 LoRA using stock ``scripts/benchmarks/reference/recording.py`` + ``scripts/training/sft.py``,
followed by held-out test-split evaluation on both the quantized model and the adapter merged back onto the dense BF16
base checkpoint.

Presets:
    gemma4-26b-moe       google/gemma-4-26B-A4B-it (26B MoE, 128 experts) vs turboderp/gemma-4-26B-A4B-it-exl3
    ministral3-14b-dense mistralai/Ministral-3-14B-Instruct-2512-BF16 (14B dense) vs turboderp/Ministral-3-14B-Instruct-2512-exl3
    lfm2-moe             LiquidAI/LFM2.5-8B-A1B (8.3B MoE, 32 experts) vs turboderp/LFM2.5-8B-A1B-exl3
    qwen3-dense          Qwen/Qwen3-8B (8.2B dense) vs turboderp/Qwen3-8B-exl3

Usage:
    python scripts/benchmarks/exl3_qlora/bitrate_sweep.py all --preset gemma4-26b-moe --dataset ultrachat --out /mnt/halo/sweep_gemma4
    python scripts/benchmarks/exl3_qlora/bitrate_sweep.py all --preset ministral3-14b-dense --dataset ultrachat --out /mnt/halo/sweep_ministral14b
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from datasets import DatasetDict, load_dataset, load_from_disk
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel
from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import halo.model_loading.exl3_quantizer  # noqa: E402, F401 - registers quant_method="exl3"
from halo.checkpoint.tools.adapter_stream_merge import merge_adapter_streaming  # noqa: E402
from halo.data.completion_spans import PADDED_SPAN_POLICY, build_training_labels  # noqa: E402
from halo.data.turn_markers import resolve_eos_token_ids  # noqa: E402
from halo.hardware import available_host_ram_bytes  # noqa: E402
from halo.model_loading.exl3_expert_lora import register_exl3_expert_lora  # noqa: E402
from halo.model_loading.model_preparation import apply_family_patches, auto_load_model  # noqa: E402

ULTRACHAT_DATASET = "HuggingFaceH4/ultrachat_200k"
ULTRACHAT_REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
ULTRACHAT_TRAIN_ROWS = 1000
ULTRACHAT_TEST_ROWS = 128
ULTRACHAT_MAX_CHARS = 3000

SEMANCY_DATASET = "UnstableLlama/semancy"
SEMANCY_REVISION = "35b5d1aebba1582f3446fe390e4172a8b5723bfa"
DATASET_CHOICES = ("ultrachat", "semancy")

DEFAULT_STEPS = 100
DEFAULT_BATCH_SIZE = 4
DEFAULT_MAX_LENGTH = 1024
DEFAULT_LR = 1.5e-4
DEFAULT_LORA_R = 16
DEFAULT_LORA_ALPHA = 32
DEFAULT_SEED = 42
MIN_FREE_GIB = 20.0

LFM2_LINEAR_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]
LFM2_EP_EXPERT_TARGETS = ["gate_up_proj", "down_proj"]
QWEN3_DENSE_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
GEMMA4_LINEAR_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
GEMMA4_EP_EXPERT_TARGETS = ["gate_up_proj", "down_proj"]
MINISTRAL3_TEXT_REGEX = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
QWEN3_8_TEXT_REGEX = (
    r".*(?:language_model\.)?layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)"
    r"|mlp\.(gate_proj|up_proj|down_proj))"
)
NEMOTRON_LINEAR_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "up_proj", "down_proj"]
NEMOTRON_EP_EXPERT_TARGETS = ["up_proj", "down_proj"]


@dataclass(frozen=True)
class SweepArm:
    """One quantization / precision point in a bitrate ladder."""

    name: str
    family: str
    bpw: float
    model_name_or_path: str
    model_revision: str
    prefers_high_free_vram: bool = False
    extra_config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PresetSpec:
    """Model family configuration and matched bitrate arms for a sweep."""

    name: str
    base_model: str
    base_revision: str
    exl3_model: str
    is_moe: bool
    assistant_template: str
    pad_token: str
    eos_token: str | None
    arms: tuple[SweepArm, ...]
    lora_r: int = DEFAULT_LORA_R
    lora_alpha: int = DEFAULT_LORA_ALPHA
    text_only: bool = False
    chat_template: str | None = None
    extra_sft_config: dict[str, Any] = field(default_factory=dict)


LFM2_BASE_MODEL = "LiquidAI/LFM2.5-8B-A1B"
LFM2_BASE_REVISION = "dd83f5cb02aa2938b66bba9a9998d38d0517c1f3"
LFM2_EXL3_MODEL = "turboderp/LFM2.5-8B-A1B-exl3"

QWEN3_BASE_MODEL = "Qwen/Qwen3-8B"
QWEN3_BASE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
QWEN3_EXL3_MODEL = "turboderp/Qwen3-8B-exl3"

GEMMA4_BASE_MODEL = "google/gemma-4-26B-A4B-it"
GEMMA4_BASE_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
GEMMA4_EXL3_MODEL = "turboderp/gemma-4-26B-A4B-it-exl3"

MINISTRAL3_14B_BASE_MODEL = "mistralai/Ministral-3-14B-Instruct-2512-BF16"
MINISTRAL3_14B_BASE_REVISION = "e4cc03482199411cf0051723b3303e2c6a93c8b6"
MINISTRAL3_14B_EXL3_MODEL = "turboderp/Ministral-3-14B-Instruct-2512-exl3"

QWEN3_8_27B_BASE_MODEL = "Qwen/Qwen3.8-27B"
QWEN3_8_27B_BASE_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
QWEN3_8_27B_EXL3_MODEL = "turboderp/Qwen3.8-27B-exl3"

NEMOTRON_120B_BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"
NEMOTRON_120B_BASE_REVISION = "fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe"
NEMOTRON_120B_EXL3_MODEL = "turboderp/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-exl3"

PRESETS: dict[str, PresetSpec] = {
    "lfm2-moe": PresetSpec(
        name="lfm2-moe",
        base_model=LFM2_BASE_MODEL,
        base_revision=LFM2_BASE_REVISION,
        exl3_model=LFM2_EXL3_MODEL,
        is_moe=True,
        assistant_template="<|im_start|>assistant\n",
        pad_token="<|pad|>",
        eos_token="<|im_end|>",
        extra_sft_config={"moe_balancing": "none"},
        arms=(
            SweepArm(
                name="exl3-2.10bpw",
                family="exl3",
                bpw=2.10,
                model_name_or_path=LFM2_EXL3_MODEL,
                model_revision="2.10bpw",
                extra_config={"use_grouped_gemm": False, "lora_target_modules": LFM2_LINEAR_TARGETS},
            ),
            SweepArm(
                name="exl3-2.53bpw",
                family="exl3",
                bpw=2.53,
                model_name_or_path=LFM2_EXL3_MODEL,
                model_revision="2.53bpw",
                extra_config={"use_grouped_gemm": False, "lora_target_modules": LFM2_LINEAR_TARGETS},
            ),
            SweepArm(
                name="exl3-3.10bpw",
                family="exl3",
                bpw=3.10,
                model_name_or_path=LFM2_EXL3_MODEL,
                model_revision="3.10bpw",
                extra_config={"use_grouped_gemm": False, "lora_target_modules": LFM2_LINEAR_TARGETS},
            ),
            SweepArm(
                name="exl3-3.53bpw",
                family="exl3",
                bpw=3.53,
                model_name_or_path=LFM2_EXL3_MODEL,
                model_revision="3.53bpw",
                extra_config={"use_grouped_gemm": False, "lora_target_modules": LFM2_LINEAR_TARGETS},
            ),
            SweepArm(
                name="exl3-4.10bpw",
                family="exl3",
                bpw=4.10,
                model_name_or_path=LFM2_EXL3_MODEL,
                model_revision="4.10bpw",
                extra_config={"use_grouped_gemm": False, "lora_target_modules": LFM2_LINEAR_TARGETS},
            ),
            SweepArm(
                name="exl3-6.10bpw",
                family="exl3",
                bpw=6.10,
                model_name_or_path=LFM2_EXL3_MODEL,
                model_revision="6.10bpw",
                extra_config={"use_grouped_gemm": False, "lora_target_modules": LFM2_LINEAR_TARGETS},
            ),
            SweepArm(
                name="exl3-8.00bpw",
                family="exl3",
                bpw=8.00,
                model_name_or_path=LFM2_EXL3_MODEL,
                model_revision="8.00bpw",
                prefers_high_free_vram=True,
                extra_config={"use_grouped_gemm": False, "lora_target_modules": LFM2_LINEAR_TARGETS},
            ),
            SweepArm(
                name="bnb-4bit-nf4",
                family="bnb4",
                bpw=4.50,
                model_name_or_path=LFM2_BASE_MODEL,
                model_revision=LFM2_BASE_REVISION,
                prefers_high_free_vram=True,
                extra_config={
                    "load_in_4bit": True,
                    "use_bnb_nested_quant": True,
                    "bnb_4bit_quant_type": "nf4",
                    "use_grouped_gemm": False,
                    "lora_target_modules": LFM2_LINEAR_TARGETS,
                    "lora_target_parameters": LFM2_EP_EXPERT_TARGETS,
                },
            ),
            SweepArm(
                name="bnb-8bit",
                family="bnb8",
                bpw=8.50,
                model_name_or_path=LFM2_BASE_MODEL,
                model_revision=LFM2_BASE_REVISION,
                prefers_high_free_vram=True,
                extra_config={
                    "load_in_8bit": True,
                    "use_grouped_gemm": False,
                    "lora_target_modules": LFM2_LINEAR_TARGETS,
                    "lora_target_parameters": LFM2_EP_EXPERT_TARGETS,
                },
            ),
            SweepArm(
                name="bf16-lora",
                family="bf16",
                bpw=16.00,
                model_name_or_path=LFM2_BASE_MODEL,
                model_revision=LFM2_BASE_REVISION,
                prefers_high_free_vram=True,
                extra_config={
                    "use_grouped_gemm": True,
                    "lora_target_modules": [*LFM2_LINEAR_TARGETS, *LFM2_EP_EXPERT_TARGETS],
                },
            ),
        ),
    ),
    "qwen3-dense": PresetSpec(
        name="qwen3-dense",
        base_model=QWEN3_BASE_MODEL,
        base_revision=QWEN3_BASE_REVISION,
        exl3_model=QWEN3_EXL3_MODEL,
        is_moe=False,
        assistant_template="<|im_start|>assistant\n",
        pad_token="<|endoftext|>",
        eos_token="<|im_end|>",
        chat_template="jinja-templates/qwen3/qwen3-multiturn.jinja",
        arms=(
            SweepArm(
                name="exl3-2.00bpw",
                family="exl3",
                bpw=2.00,
                model_name_or_path=QWEN3_EXL3_MODEL,
                model_revision="2.0bpw",
                extra_config={"lora_target_modules": QWEN3_DENSE_TARGETS},
            ),
            SweepArm(
                name="exl3-2.50bpw",
                family="exl3",
                bpw=2.50,
                model_name_or_path=QWEN3_EXL3_MODEL,
                model_revision="2.5bpw",
                extra_config={"lora_target_modules": QWEN3_DENSE_TARGETS},
            ),
            SweepArm(
                name="exl3-3.00bpw",
                family="exl3",
                bpw=3.00,
                model_name_or_path=QWEN3_EXL3_MODEL,
                model_revision="3.0bpw",
                extra_config={"lora_target_modules": QWEN3_DENSE_TARGETS},
            ),
            SweepArm(
                name="exl3-3.50bpw",
                family="exl3",
                bpw=3.50,
                model_name_or_path=QWEN3_EXL3_MODEL,
                model_revision="3.5bpw",
                extra_config={"lora_target_modules": QWEN3_DENSE_TARGETS},
            ),
            SweepArm(
                name="exl3-4.00bpw",
                family="exl3",
                bpw=4.00,
                model_name_or_path=QWEN3_EXL3_MODEL,
                model_revision="4.0bpw",
                extra_config={"lora_target_modules": QWEN3_DENSE_TARGETS},
            ),
            SweepArm(
                name="exl3-6.00bpw",
                family="exl3",
                bpw=6.00,
                model_name_or_path=QWEN3_EXL3_MODEL,
                model_revision="6.0bpw",
                extra_config={"lora_target_modules": QWEN3_DENSE_TARGETS},
            ),
            SweepArm(
                name="exl3-8.00bpw",
                family="exl3",
                bpw=8.00,
                model_name_or_path=QWEN3_EXL3_MODEL,
                model_revision="8.0bpw_H8",
                prefers_high_free_vram=True,
                extra_config={"lora_target_modules": QWEN3_DENSE_TARGETS},
            ),
            SweepArm(
                name="bnb-4bit-nf4",
                family="bnb4",
                bpw=4.50,
                model_name_or_path=QWEN3_BASE_MODEL,
                model_revision=QWEN3_BASE_REVISION,
                extra_config={
                    "load_in_4bit": True,
                    "use_bnb_nested_quant": True,
                    "bnb_4bit_quant_type": "nf4",
                    "lora_target_modules": QWEN3_DENSE_TARGETS,
                },
            ),
            SweepArm(
                name="bnb-8bit",
                family="bnb8",
                bpw=8.50,
                model_name_or_path=QWEN3_BASE_MODEL,
                model_revision=QWEN3_BASE_REVISION,
                prefers_high_free_vram=True,
                extra_config={
                    "load_in_8bit": True,
                    "lora_target_modules": QWEN3_DENSE_TARGETS,
                },
            ),
            SweepArm(
                name="bf16-lora",
                family="bf16",
                bpw=16.00,
                model_name_or_path=QWEN3_BASE_MODEL,
                model_revision=QWEN3_BASE_REVISION,
                prefers_high_free_vram=True,
                extra_config={"lora_target_modules": QWEN3_DENSE_TARGETS},
            ),
        ),
    ),
    "gemma4-26b-moe": PresetSpec(
        name="gemma4-26b-moe",
        base_model=GEMMA4_BASE_MODEL,
        base_revision=GEMMA4_BASE_REVISION,
        exl3_model=GEMMA4_EXL3_MODEL,
        is_moe=True,
        assistant_template="<|turn>model\n",
        pad_token="<pad>",
        eos_token=None,
        lora_r=8,
        lora_alpha=16,
        chat_template="jinja-templates/gemma4/gemma4-chat.jinja",
        extra_sft_config={"moe_balancing": "none"},
        arms=(
            *(
                SweepArm(
                    name=f"exl3-{rev}",
                    family="exl3",
                    bpw=float(rev.removesuffix("bpw")),
                    model_name_or_path=GEMMA4_EXL3_MODEL,
                    model_revision=rev,
                    extra_config={"use_grouped_gemm": False, "lora_target_modules": GEMMA4_LINEAR_TARGETS},
                )
                for rev in ("2.10bpw", "2.54bpw", "3.10bpw", "3.54bpw", "4.10bpw", "5.10bpw", "6.10bpw")
            ),
            SweepArm(
                name="bnb-4bit-nf4",
                family="bnb4",
                bpw=4.50,
                model_name_or_path=GEMMA4_BASE_MODEL,
                model_revision=GEMMA4_BASE_REVISION,
                prefers_high_free_vram=True,
                extra_config={
                    "load_in_4bit": True,
                    "use_bnb_nested_quant": True,
                    "bnb_4bit_quant_type": "nf4",
                    "use_grouped_gemm": False,
                    "lora_target_modules": GEMMA4_LINEAR_TARGETS,
                    "lora_target_parameters": GEMMA4_EP_EXPERT_TARGETS,
                },
            ),
            SweepArm(
                name="bnb-8bit",
                family="bnb8",
                bpw=8.50,
                model_name_or_path=GEMMA4_BASE_MODEL,
                model_revision=GEMMA4_BASE_REVISION,
                prefers_high_free_vram=True,
                extra_config={
                    "load_in_8bit": True,
                    "use_grouped_gemm": False,
                    "lora_target_modules": GEMMA4_LINEAR_TARGETS,
                    "lora_target_parameters": GEMMA4_EP_EXPERT_TARGETS,
                },
            ),
            SweepArm(
                name="bf16-lora",
                family="bf16",
                bpw=16.00,
                model_name_or_path=GEMMA4_BASE_MODEL,
                model_revision=GEMMA4_BASE_REVISION,
                prefers_high_free_vram=True,
                extra_config={
                    "use_grouped_gemm": True,
                    "lora_target_modules": [*GEMMA4_LINEAR_TARGETS, *GEMMA4_EP_EXPERT_TARGETS],
                },
            ),
        ),
    ),
    "ministral3-14b-dense": PresetSpec(
        name="ministral3-14b-dense",
        base_model=MINISTRAL3_14B_BASE_MODEL,
        base_revision=MINISTRAL3_14B_BASE_REVISION,
        exl3_model=MINISTRAL3_14B_EXL3_MODEL,
        is_moe=False,
        assistant_template="[/INST]",
        pad_token="<pad>",
        eos_token="</s>",
        chat_template="jinja-templates/mistral4/mistral4-multiturn.jinja",
        arms=(
            *(
                SweepArm(
                    name=f"exl3-{rev}",
                    family="exl3",
                    bpw=float(rev.removesuffix("bpw")),
                    model_name_or_path=MINISTRAL3_14B_EXL3_MODEL,
                    model_revision=rev,
                    extra_config={"lora_target_modules": MINISTRAL3_TEXT_REGEX},
                )
                for rev in ("2.00bpw", "2.50bpw", "3.00bpw", "3.50bpw", "4.00bpw", "5.00bpw", "6.00bpw", "8.00bpw")
            ),
            SweepArm(
                name="bnb-4bit-nf4",
                family="bnb4",
                bpw=4.50,
                model_name_or_path=MINISTRAL3_14B_BASE_MODEL,
                model_revision=MINISTRAL3_14B_BASE_REVISION,
                prefers_high_free_vram=True,
                extra_config={
                    "load_in_4bit": True,
                    "use_bnb_nested_quant": True,
                    "bnb_4bit_quant_type": "nf4",
                    "lora_target_modules": MINISTRAL3_TEXT_REGEX,
                },
            ),
            SweepArm(
                name="bnb-8bit",
                family="bnb8",
                bpw=8.50,
                model_name_or_path=MINISTRAL3_14B_BASE_MODEL,
                model_revision=MINISTRAL3_14B_BASE_REVISION,
                prefers_high_free_vram=True,
                extra_config={
                    "load_in_8bit": True,
                    "lora_target_modules": MINISTRAL3_TEXT_REGEX,
                },
            ),
            SweepArm(
                name="bf16-lora",
                family="bf16",
                bpw=16.00,
                model_name_or_path=MINISTRAL3_14B_BASE_MODEL,
                model_revision=MINISTRAL3_14B_BASE_REVISION,
                prefers_high_free_vram=True,
                extra_config={"lora_target_modules": MINISTRAL3_TEXT_REGEX},
            ),
        ),
    ),
    "qwen3_8-27b-scp": PresetSpec(
        name="qwen3_8-27b-scp",
        base_model=QWEN3_8_27B_BASE_MODEL,
        base_revision=QWEN3_8_27B_BASE_REVISION,
        exl3_model=QWEN3_8_27B_EXL3_MODEL,
        is_moe=False,
        text_only=True,
        assistant_template="<|im_start|>assistant\n",
        pad_token="<|endoftext|>",
        eos_token="<|im_end|>",
        chat_template="jinja-templates/qwen3/qwen3-multiturn.jinja",
        extra_sft_config={"text_only_model": True},
        arms=(
            *(
                SweepArm(
                    name=f"exl3-{rev.lower()}",
                    family="exl3",
                    bpw=float(rev.removeprefix("SCP_").removesuffix("bpw")),
                    model_name_or_path=QWEN3_8_27B_EXL3_MODEL,
                    model_revision=rev,
                    extra_config={"lora_target_modules": QWEN3_8_TEXT_REGEX},
                )
                for rev in (
                    "SCP_1.75bpw",
                    "SCP_2.00bpw",
                    "SCP_2.20bpw",
                    "SCP_3.00bpw",
                    "SCP_4.00bpw",
                    "SCP_5.00bpw",
                    "SCP_6.00bpw",
                )
            ),
            SweepArm(
                name="exl3-legacy_2.00bpw",
                family="exl3",
                bpw=2.00,
                model_name_or_path=QWEN3_8_27B_EXL3_MODEL,
                model_revision="2.00bpw",
                extra_config={"lora_target_modules": QWEN3_8_TEXT_REGEX},
            ),
            SweepArm(
                name="bnb-4bit-nf4",
                family="bnb4",
                bpw=4.50,
                model_name_or_path=QWEN3_8_27B_BASE_MODEL,
                model_revision=QWEN3_8_27B_BASE_REVISION,
                prefers_high_free_vram=True,
                extra_config={
                    "load_in_4bit": True,
                    "use_bnb_nested_quant": True,
                    "bnb_4bit_quant_type": "nf4",
                    "lora_target_modules": QWEN3_8_TEXT_REGEX,
                },
            ),
            SweepArm(
                name="bnb-8bit",
                family="bnb8",
                bpw=8.50,
                model_name_or_path=QWEN3_8_27B_BASE_MODEL,
                model_revision=QWEN3_8_27B_BASE_REVISION,
                prefers_high_free_vram=True,
                extra_config={
                    "load_in_8bit": True,
                    "lora_target_modules": QWEN3_8_TEXT_REGEX,
                },
            ),
            SweepArm(
                name="bf16-lora",
                family="bf16",
                bpw=16.00,
                model_name_or_path=QWEN3_8_27B_BASE_MODEL,
                model_revision=QWEN3_8_27B_BASE_REVISION,
                prefers_high_free_vram=True,
                extra_config={"lora_target_modules": QWEN3_8_TEXT_REGEX},
            ),
        ),
    ),
    "nemotron3_5-120b-sc": PresetSpec(
        name="nemotron3_5-120b-sc",
        base_model=NEMOTRON_120B_BASE_MODEL,
        base_revision=NEMOTRON_120B_BASE_REVISION,
        exl3_model=NEMOTRON_120B_EXL3_MODEL,
        is_moe=True,
        text_only=True,
        assistant_template="<|im_start|>assistant\n",
        pad_token="<unk>",
        eos_token=None,
        lora_r=8,
        lora_alpha=16,
        extra_sft_config={"text_only_model": True, "moe_balancing": "none"},
        arms=(
            *(
                SweepArm(
                    name=f"exl3-{rev}",
                    family="exl3",
                    bpw=float(rev.removeprefix("sc_").removesuffix("bpw")),
                    model_name_or_path=NEMOTRON_120B_EXL3_MODEL,
                    model_revision=rev,
                    extra_config={"use_grouped_gemm": False, "lora_target_modules": NEMOTRON_LINEAR_TARGETS},
                )
                # sc_1.70bpw quantizes language_model.backbone.embeddings (nn.Embedding, unsupported).
                for rev in ("sc_2.23bpw", "sc_2.70bpw", "sc_3.23bpw", "sc_3.70bpw", "sc_4.23bpw")
            ),
            SweepArm(
                name="bnb-4bit-nf4",
                family="bnb4",
                bpw=4.50,
                model_name_or_path=NEMOTRON_120B_BASE_MODEL,
                model_revision=NEMOTRON_120B_BASE_REVISION,
                prefers_high_free_vram=True,
                extra_config={
                    "load_in_4bit": True,
                    "use_bnb_nested_quant": True,
                    "bnb_4bit_quant_type": "nf4",
                    "use_grouped_gemm": False,
                    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"],
                    "lora_target_parameters": ["experts.up_proj", "experts.down_proj"],
                },
            ),
            SweepArm(
                name="bnb-8bit",
                family="bnb8",
                bpw=8.50,
                model_name_or_path=NEMOTRON_120B_BASE_MODEL,
                model_revision=NEMOTRON_120B_BASE_REVISION,
                prefers_high_free_vram=True,
                extra_config={
                    "load_in_8bit": True,
                    "use_grouped_gemm": False,
                    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"],
                    "lora_target_parameters": ["experts.up_proj", "experts.down_proj"],
                },
            ),
            SweepArm(
                name="bf16-lora",
                family="bf16",
                bpw=16.00,
                model_name_or_path=NEMOTRON_120B_BASE_MODEL,
                model_revision=NEMOTRON_120B_BASE_REVISION,
                prefers_high_free_vram=True,
                extra_config={
                    "use_grouped_gemm": False,
                    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"],
                    "lora_target_parameters": ["experts.up_proj", "experts.down_proj"],
                },
            ),
        ),
    ),
}


def require_disk_headroom(path: Path, min_free_gib: float = MIN_FREE_GIB) -> float:
    """Ensure ``path`` sits on a volume with at least ``min_free_gib`` available."""
    path.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(path).free / 2**30
    if free_gib < min_free_gib:
        raise RuntimeError(f"{path} has only {free_gib:.1f} GiB free (< {min_free_gib:.1f} GiB required).")
    return free_gib


def select_arms(preset: PresetSpec, selected: str | None) -> list[SweepArm]:
    arm_by_name = {arm.name: arm for arm in preset.arms}
    if not selected or selected == "all":
        return list(preset.arms)
    names = [item.strip() for item in selected.split(",") if item.strip()]
    unknown = [name for name in names if name not in arm_by_name]
    if unknown:
        raise ValueError(f"Unknown arm(s) {unknown} for preset {preset.name!r}; valid choices: {list(arm_by_name)}")
    return [arm_by_name[name] for name in names]


def dataset_disk_dir(out_dir: Path, dataset_name: str = "ultrachat") -> Path:
    return out_dir / ("semancy_v1_disk" if dataset_name == "semancy" else "ultrachat_200k_disk")


def dataset_provenance(dataset_name: str) -> str:
    if dataset_name == "semancy":
        return f"{SEMANCY_DATASET}@{SEMANCY_REVISION}"
    return (
        f"{ULTRACHAT_DATASET}@{ULTRACHAT_REVISION}"
        f"[train_sft:{ULTRACHAT_TRAIN_ROWS},test_sft:{ULTRACHAT_TEST_ROWS},<={ULTRACHAT_MAX_CHARS}chars]"
    )


def _conversation_fits_budget(row: dict[str, Any], max_chars: int = ULTRACHAT_MAX_CHARS) -> bool:
    messages = row.get("messages") or []
    return bool(messages) and sum(len(m.get("content") or "") for m in messages) <= max_chars


def build_sft_config(
    preset: PresetSpec,
    arm: SweepArm,
    out_dir: Path,
    steps: int,
    batch_size: int,
    grad_accum: int = 1,
    dataset_name: str = "ultrachat",
) -> dict[str, Any]:
    """Build a stock ``scripts/training/sft.py`` YAML config for ``arm``."""
    arm_dir = out_dir / "runs" / arm.name
    cfg: dict[str, Any] = {
        "model_name_or_path": arm.model_name_or_path,
        "model_revision": arm.model_revision,
        "dataset": [str(dataset_disk_dir(out_dir, dataset_name))],
        "conversation_field": "messages",
        "assistant_message_template": preset.assistant_template,
        "pad_token": preset.pad_token,
        "train_on_completions_only": True,
        "packing": False,
        "max_length": DEFAULT_MAX_LENGTH,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "gradient_checkpointing": True,
        "bf16": True,
        "attn_implementation": "sdpa",
        "use_liger_kernel": False,
        "max_steps": steps,
        "learning_rate": DEFAULT_LR,
        "lr_scheduler_type": "cosine",
        "warmup_steps": max(1, steps // 10),
        "seed": DEFAULT_SEED,
        "data_seed": DEFAULT_SEED,
        "logging_steps": 1,
        "logging_first_step": True,
        "eval_strategy": "no",
        "save_strategy": "steps",
        "save_steps": steps,
        "save_only_model": True,
        "save_total_limit": 1,
        "overwrite_output_dir": True,
        "output_dir": str(arm_dir / "checkpoints"),
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_num_workers": 2,
        "use_peft": True,
        "lora_r": preset.lora_r,
        "lora_alpha": preset.lora_alpha,
        "lora_dropout": 0.0,
    }
    if preset.eos_token is not None:
        cfg["eos_token"] = preset.eos_token
    if preset.chat_template is not None:
        cfg["chat_template"] = preset.chat_template
        cfg["force_chat_template"] = True
    cfg.update(preset.extra_sft_config)
    cfg.update(arm.extra_config)
    return cfg


def prefetch_assets(preset: PresetSpec, out_dir: Path, arms: list[SweepArm], dataset_name: str = "ultrachat") -> None:
    """Download dataset and all unique model snapshots before GPU timing starts."""
    free_gib = require_disk_headroom(out_dir, min_free_gib=45.0)
    print(f"[prefetch] {out_dir} free space: {free_gib:.1f} GiB", flush=True)

    ds_dir = dataset_disk_dir(out_dir, dataset_name)
    if not ds_dir.exists():
        if dataset_name == "semancy":
            print(f"[prefetch] Saving {SEMANCY_DATASET}@{SEMANCY_REVISION[:8]} -> {ds_dir}", flush=True)
            ds = load_dataset(SEMANCY_DATASET, revision=SEMANCY_REVISION)
        else:
            print(f"[prefetch] Building {ULTRACHAT_DATASET}@{ULTRACHAT_REVISION[:8]} slice -> {ds_dir}", flush=True)
            raw_train = load_dataset(ULTRACHAT_DATASET, revision=ULTRACHAT_REVISION, split="train_sft[:15000]")
            raw_test = load_dataset(ULTRACHAT_DATASET, revision=ULTRACHAT_REVISION, split="test_sft[:4000]")
            train_fit = raw_train.filter(_conversation_fits_budget).select(range(ULTRACHAT_TRAIN_ROWS))
            test_fit = raw_test.filter(_conversation_fits_budget).select(range(ULTRACHAT_TEST_ROWS))
            ds = DatasetDict({"train": train_fit, "test": test_fit})
        ds.save_to_disk(str(ds_dir))
    else:
        ds = load_from_disk(str(ds_dir))
    print(f"[prefetch] {dataset_name} splits: train={len(ds['train'])}, test={len(ds['test'])}", flush=True)

    seen: set[tuple[str, str]] = {(preset.base_model, preset.base_revision)}
    for arm in arms:
        seen.add((arm.model_name_or_path, arm.model_revision))

    for repo_id, revision in sorted(seen):
        t0 = time.time()
        local = snapshot_download(repo_id=repo_id, revision=revision)
        safetensors_bytes = sum(p.stat().st_size for p in Path(local).glob("*.safetensors"))
        print(
            f"[prefetch] {repo_id} @ {revision}: {safetensors_bytes / 2**30:.2f} GiB ({time.time() - t0:.1f}s)",
            flush=True,
        )


def run_one_arm(
    preset: PresetSpec,
    arm: SweepArm,
    gpu_id: str,
    out_dir: Path,
    steps: int,
    batch_size: int,
    grad_accum: int,
    dataset_name: str = "ultrachat",
) -> dict[str, Any]:
    """Run ``recording.py scripts/training/sft.py`` for a single arm on ``gpu_id``."""
    arm_dir = out_dir / "runs" / arm.name
    arm_dir.mkdir(parents=True, exist_ok=True)
    recording_path = arm_dir / "recording.json"
    adapter_dir = arm_dir / "checkpoints" / f"checkpoint-{steps}"
    if recording_path.exists() and (adapter_dir / "adapter_config.json").exists():
        rec = json.loads(recording_path.read_text())
        if rec.get("num_steps") == steps:
            print(f"[run] SKIP {arm.name} (already completed {steps} steps)", flush=True)
            return rec

    cfg = build_sft_config(
        preset, arm, out_dir, steps=steps, batch_size=batch_size, grad_accum=grad_accum, dataset_name=dataset_name
    )
    cfg_path = arm_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    log_path = arm_dir / "train.log"

    worker_data_root = arm_dir / "data_root"
    worker_data_root.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu_id),
        "REF_OUT": str(recording_path),
        "PYTHONUNBUFFERED": "1",
        "HALO_DATA_ROOT": str(worker_data_root),
    }

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts/benchmarks/reference/recording.py"),
        "scripts/training/sft.py",
        str(cfg_path),
    ]
    print(f"[run] START {arm.name} on GPU {gpu_id} -> {log_path}", flush=True)
    t0 = time.time()
    with log_path.open("w") as log_file:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, stdout=log_file, stderr=subprocess.STDOUT, check=False)
    elapsed = time.time() - t0
    if proc.returncode != 0 or not recording_path.exists():
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-35:])
        raise RuntimeError(f"{arm.name} failed on GPU {gpu_id} (rc={proc.returncode}, {elapsed:.1f}s):\n{tail}")

    rec = json.loads(recording_path.read_text())
    print(
        f"[run] DONE  {arm.name} on GPU {gpu_id} in {elapsed:.1f}s: "
        f"tok/s={rec['tokens_per_second_per_gpu']:.1f}, "
        f"peak_alloc={rec['peak_mem_allocated_gib']:.2f} GiB, "
        f"loss[0]={rec['losses'][0]:.4f} -> loss[-1]={rec['losses'][-1]:.4f}",
        flush=True,
    )
    return rec


def run_parallel_arms(
    preset: PresetSpec,
    out_dir: Path,
    arms: list[SweepArm],
    gpus: list[str],
    steps: int,
    batch_size: int,
    grad_accum: int,
    dataset_name: str = "ultrachat",
) -> None:
    """Schedule arms across the provided GPUs, keeping full-BF16/BnB loads on the clean secondary GPU when paired."""
    if len(gpus) == 1:
        for arm in arms:
            run_one_arm(
                preset,
                arm,
                gpus[0],
                out_dir,
                steps=steps,
                batch_size=batch_size,
                grad_accum=grad_accum,
                dataset_name=dataset_name,
            )
        return

    primary_gpu, high_vram_gpu = gpus[0], gpus[-1]
    compact_queue = [arm for arm in arms if not arm.prefers_high_free_vram]
    heavy_queue = [arm for arm in arms if arm.prefers_high_free_vram]
    queue_lock = threading.Lock()

    def worker(gpu_id: str, own_queue: list[SweepArm], other_queue: list[SweepArm], can_steal_heavy: bool) -> None:
        while True:
            with queue_lock:
                arm: SweepArm | None = None
                if own_queue:
                    arm = own_queue.pop(0)
                elif other_queue and (can_steal_heavy or not other_queue[0].prefers_high_free_vram):
                    arm = other_queue.pop(0)
            if arm is None:
                return
            run_one_arm(
                preset,
                arm,
                gpu_id,
                out_dir,
                steps=steps,
                batch_size=batch_size,
                grad_accum=grad_accum,
                dataset_name=dataset_name,
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(worker, primary_gpu, compact_queue, heavy_queue, False),
            pool.submit(worker, high_vram_gpu, heavy_queue, compact_queue, True),
        ]
        for fut in as_completed(futures):
            fut.result()


def build_eval_batches(
    preset: PresetSpec, out_dir: Path, batch_size: int = 4, dataset_name: str = "ultrachat"
) -> list[dict[str, torch.Tensor]]:
    """Tokenize and completion-mask all held-out test rows identically to ``scripts/training/sft.py``."""
    ds = load_from_disk(str(dataset_disk_dir(out_dir, dataset_name)))["test"]
    tokenizer = AutoTokenizer.from_pretrained(preset.base_model, revision=preset.base_revision)
    tokenizer.pad_token = preset.pad_token
    if preset.eos_token is not None:
        tokenizer.eos_token = preset.eos_token
    if preset.chat_template is not None:
        tokenizer.chat_template = (REPO_ROOT / preset.chat_template).read_text()
    hf_config = AutoConfig.from_pretrained(preset.base_model, revision=preset.base_revision)
    eos_ids = resolve_eos_token_ids(tokenizer, hf_config, None)

    rows: list[list[int]] = []
    for item in ds:
        enc = tokenizer.apply_chat_template(item["messages"], tokenize=True)
        ids = list(enc["input_ids"] if isinstance(enc, dict) or hasattr(enc, "input_ids") else enc)[
            :DEFAULT_MAX_LENGTH
        ]
        rows.append(ids)

    pad_id = tokenizer.pad_token_id
    batches: list[dict[str, torch.Tensor]] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        width = max(len(ids) for ids in chunk)
        input_ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for idx, row_ids in enumerate(chunk):
            input_ids[idx, : len(row_ids)] = torch.tensor(row_ids, dtype=torch.long)
            attention_mask[idx, : len(row_ids)] = 1
        labels = build_training_labels(
            input_ids,
            tokenizer,
            preset.assistant_template,
            train_on_completions_only=True,
            attention_mask=attention_mask,
            eos_token_ids=eos_ids,
            span_policy=PADDED_SPAN_POLICY,
        )
        batches.append({"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels})
    return batches


@torch.no_grad()
def score_model_nll(
    model: torch.nn.Module, batches: list[dict[str, torch.Tensor]], device: torch.device
) -> dict[str, float]:
    """Exact token-weighted cross-entropy NLL and token accuracy over ``batches``."""
    model.eval()
    total_nll = 0.0
    total_correct = 0
    total_tokens = 0
    for batch in batches:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        valid = shift_labels != -100
        count = int(valid.sum().item())
        if count == 0:
            continue
        loss_sum = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total_nll += float(loss_sum.item())
        preds = shift_logits.argmax(dim=-1)
        total_correct += int((preds[valid] == shift_labels[valid]).sum().item())
        total_tokens += count
    mean_nll = total_nll / max(total_tokens, 1)
    return {
        "eval_loss": mean_nll,
        "eval_ppl": math.exp(min(mean_nll, 20.0)),
        "eval_token_acc": total_correct / max(total_tokens, 1),
        "eval_tokens": total_tokens,
    }


def checkpoint_weight_gib(repo_id: str, revision: str) -> float:
    local = snapshot_download(repo_id=repo_id, revision=revision, local_files_only=True)
    return sum(p.stat().st_size for p in Path(local).glob("*.safetensors")) / 2**30


def _stage_snapshot_to_shm(repo_id: str, revision: str | None, tag: str) -> Path | None:
    """Copy a cached snapshot onto ``/dev/shm`` with parallel workers to avoid FUSE per-tensor RPC latency on 100k-key MoEs."""
    shm = Path("/dev/shm")
    if not shm.is_dir():
        return None
    snap = Path(snapshot_download(repo_id=repo_id, revision=revision, local_files_only=True))
    entries = [p for p in snap.iterdir() if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in entries)
    headroom = 280 * 2**30
    avail_ram = available_host_ram_bytes() or 0
    if avail_ram < total_bytes + headroom or shutil.disk_usage(shm).free < total_bytes + headroom:
        return None
    dest = shm / f"_halo_eval_{tag}"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=24) as pool:
        futs = [pool.submit(shutil.copyfile, src, dest / src.name) for src in entries]
        for fut in futs:
            fut.result()
    print(
        f"[eval] Staged {repo_id}@{revision} ({total_bytes / 2**30:.1f} GiB) -> {dest} in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return dest


def _load_model_for_eval(
    model_id: str, *, revision: str | None = None, text_only: bool = False, **load_kwargs: Any
) -> torch.nn.Module:
    rev = None if os.path.isdir(model_id) else revision
    hf_config = AutoConfig.from_pretrained(model_id, revision=rev)
    apply_family_patches(hf_config, "sdpa")
    return auto_load_model(model_id, revision=rev, text_only=text_only, **load_kwargs)


def evaluate_all_arms(
    preset: PresetSpec, out_dir: Path, arms: list[SweepArm], gpu_id: str, steps: int, dataset_name: str = "ultrachat"
) -> dict[str, Any]:
    """Score every arm at step 0, step N (on its quantized base), and step N merged onto dense BF16."""
    device = torch.device(f"cuda:{gpu_id}")
    batches = build_eval_batches(preset, out_dir, dataset_name=dataset_name)
    eval_path = out_dir / "eval_results.json"
    results: dict[str, Any] = json.loads(eval_path.read_text()) if eval_path.exists() else {"arms": {}}

    pending_arms = [
        arm for arm in arms if not (arm.name in results["arms"] and "bf16_merged_stepN" in results["arms"][arm.name])
    ]
    staged_base = (
        _stage_snapshot_to_shm(preset.base_model, preset.base_revision, "bf16_base")
        if ("bf16_base_step0" not in results or pending_arms)
        else None
    )
    base_source = str(staged_base) if staged_base is not None else preset.base_model
    base_rev = None if staged_base is not None else preset.base_revision

    try:
        if "bf16_base_step0" not in results:
            print("[eval] Scoring untrained dense BF16 base model...", flush=True)
            bf16_base = _load_model_for_eval(
                base_source,
                revision=base_rev,
                text_only=preset.text_only,
                dtype=torch.bfloat16,
                device_map={"": device},
            )
            results["bf16_base_step0"] = score_model_nll(bf16_base, batches, device)
            del bf16_base
            torch.cuda.empty_cache()
            eval_path.write_text(json.dumps(results, indent=2))
            print(f"[eval] BF16 base step 0: {results['bf16_base_step0']}", flush=True)

        verified_dense_stream_merge = False
        for arm in arms:
            if arm.name in results["arms"] and "bf16_merged_stepN" in results["arms"][arm.name]:
                print(f"[eval] SKIP {arm.name} (already scored)", flush=True)
                continue

            adapter_dir = out_dir / "runs" / arm.name / "checkpoints" / f"checkpoint-{steps}"
            if not (adapter_dir / "adapter_config.json").exists():
                raise FileNotFoundError(f"Missing trained adapter for {arm.name} at {adapter_dir}")

            print(
                f"[eval] Scoring {arm.name} (step 0 + step {steps} native + step {steps} merged onto BF16)...",
                flush=True,
            )
            arm_eval: dict[str, Any] = {
                "disk_checkpoint_gib": checkpoint_weight_gib(arm.model_name_or_path, arm.model_revision),
            }

            # 1. Native base (step 0) + trained adapter over native base (step N).
            if arm.family == "exl3":
                staged_exl3 = _stage_snapshot_to_shm(arm.model_name_or_path, arm.model_revision, "exl3_arm")
                try:
                    exl3_source = str(staged_exl3) if staged_exl3 is not None else arm.model_name_or_path
                    exl3_rev = None if staged_exl3 is not None else arm.model_revision
                    q_base = _load_model_for_eval(
                        exl3_source,
                        revision=exl3_rev,
                        text_only=preset.text_only,
                        dtype=torch.bfloat16,
                        device_map={"": device},
                    )
                    torch.cuda.synchronize(device)
                    arm_eval["loaded_model_allocated_gib"] = torch.cuda.memory_allocated(device) / 2**30
                    arm_eval["native_step0"] = score_model_nll(q_base, batches, device)
                    lora_cfg = LoraConfig.from_pretrained(str(adapter_dir))
                    register_exl3_expert_lora(q_base, lora_cfg)
                    q_peft = PeftModel.from_pretrained(q_base, str(adapter_dir), config=lora_cfg)
                    arm_eval["native_stepN"] = score_model_nll(q_peft, batches, device)
                    del q_peft, q_base
                    torch.cuda.empty_cache()
                finally:
                    if staged_exl3 is not None:
                        shutil.rmtree(staged_exl3, ignore_errors=True)
            elif arm.family in ("bnb4", "bnb8"):
                q_cfg = (
                    BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                    )
                    if arm.family == "bnb4"
                    else BitsAndBytesConfig(load_in_8bit=True)
                )
                q_base = _load_model_for_eval(
                    base_source,
                    revision=base_rev,
                    text_only=preset.text_only,
                    quantization_config=q_cfg,
                    dtype=torch.bfloat16,
                    device_map={"": device},
                )
                torch.cuda.synchronize(device)
                arm_eval["loaded_model_allocated_gib"] = torch.cuda.memory_allocated(device) / 2**30
                arm_eval["native_step0"] = score_model_nll(q_base, batches, device)
                q_peft = PeftModel.from_pretrained(q_base, str(adapter_dir))
                arm_eval["native_stepN"] = score_model_nll(q_peft, batches, device)
                del q_peft, q_base
                torch.cuda.empty_cache()
            else:
                arm_eval["loaded_model_allocated_gib"] = arm_eval["disk_checkpoint_gib"]
                arm_eval["native_step0"] = results["bf16_base_step0"]

            # 2. Post-merge onto dense BF16 base checkpoint.
            # MoE EXL3 adapters hold stacked 3-D expert factors that require streaming merge; 2-D LoRA and PEFT
            # target_parameters adapters apply directly onto the BF16 base via PeftModel (exercising streaming merge once
            # on dense too).
            needs_streaming_merge = (preset.is_moe and arm.family == "exl3") or (
                not preset.is_moe and not preset.text_only and arm.family == "exl3" and not verified_dense_stream_merge
            )
            if needs_streaming_merge:
                shm_tmp = Path("/dev/shm")
                local_tmp = Path("/tmp")
                avail_ram = available_host_ram_bytes() or 0
                if shm_tmp.is_dir() and avail_ram >= 520 * 2**30 and shutil.disk_usage(shm_tmp).free >= 260 * 2**30:
                    merge_parent = shm_tmp
                elif shutil.disk_usage(local_tmp).free / 2**30 >= 260.0:
                    merge_parent = local_tmp
                else:
                    merge_parent = out_dir
                temp_merged = merge_parent / "_tmp_merged_bf16"
                if temp_merged.exists():
                    shutil.rmtree(temp_merged)
                merge_adapter_streaming(
                    str(adapter_dir),
                    str(temp_merged),
                    base_model=base_source,
                    base_revision=base_rev,
                    verbose=False,
                )
                bf16_merged = _load_model_for_eval(
                    str(temp_merged), text_only=preset.text_only, dtype=torch.bfloat16, device_map={"": device}
                )
                scored_merged = score_model_nll(bf16_merged, batches, device)
                arm_eval["bf16_merged_stepN"] = scored_merged
                if arm.family == "bf16":
                    arm_eval["native_stepN"] = scored_merged
                del bf16_merged
                torch.cuda.empty_cache()
                shutil.rmtree(temp_merged, ignore_errors=True)
                verified_dense_stream_merge = True
            else:
                bf16_base = _load_model_for_eval(
                    base_source,
                    revision=base_rev,
                    text_only=preset.text_only,
                    dtype=torch.bfloat16,
                    device_map={"": device},
                )
                bf16_peft = PeftModel.from_pretrained(bf16_base, str(adapter_dir))
                scored_merged = score_model_nll(bf16_peft, batches, device)
                arm_eval["bf16_merged_stepN"] = scored_merged
                if arm.family == "bf16":
                    arm_eval["native_stepN"] = scored_merged
                del bf16_peft, bf16_base
                torch.cuda.empty_cache()

            results["arms"][arm.name] = arm_eval
            eval_path.write_text(json.dumps(results, indent=2))
            print(
                f"[eval] DONE {arm.name}: loaded={arm_eval['loaded_model_allocated_gib']:.2f} GiB | "
                f"native_loss {arm_eval['native_step0']['eval_loss']:.4f} -> {arm_eval['native_stepN']['eval_loss']:.4f} | "
                f"bf16_merged_loss {arm_eval['bf16_merged_stepN']['eval_loss']:.4f} "
                f"(acc {arm_eval['bf16_merged_stepN']['eval_token_acc']:.2%})",
                flush=True,
            )
    finally:
        if staged_base is not None:
            shutil.rmtree(staged_base, ignore_errors=True)
    return results


def print_report(preset: PresetSpec, out_dir: Path, arms: list[SweepArm], dataset_name: str = "ultrachat") -> None:
    """Join ``recording.json`` and ``eval_results.json`` into a single summary table and JSON artifact."""
    eval_path = out_dir / "eval_results.json"
    eval_data = json.loads(eval_path.read_text()) if eval_path.exists() else {"arms": {}}
    bf16_step0 = eval_data.get("bf16_base_step0", {}).get("eval_loss")

    summary_rows: list[dict[str, Any]] = []
    reference_digests: list[str] | None = None
    for arm in arms:
        rec_path = out_dir / "runs" / arm.name / "recording.json"
        if not rec_path.exists():
            continue
        rec = json.loads(rec_path.read_text())
        digests = rec.get("batch_digests", [])
        if reference_digests is None:
            reference_digests = digests
        digest_match = digests == reference_digests

        ev = eval_data.get("arms", {}).get(arm.name, {})
        losses = rec["losses"]
        row = {
            "arm": arm.name,
            "family": arm.family,
            "bpw": arm.bpw,
            "disk_gib": ev.get("disk_checkpoint_gib"),
            "loaded_gib": ev.get("loaded_model_allocated_gib"),
            "peak_alloc_gib": rec["peak_mem_allocated_gib"],
            "peak_res_gib": rec["peak_mem_reserved_gib"],
            "tok_per_s": rec["tokens_per_second_per_gpu"],
            "ttfs_s": rec["time_to_first_step_s"],
            "train_loss_first10": sum(losses[:10]) / min(len(losses), 10),
            "train_loss_last10": sum(losses[-10:]) / min(len(losses), 10),
            "native_eval_step0": ev.get("native_step0", {}).get("eval_loss"),
            "native_eval_stepN": ev.get("native_stepN", {}).get("eval_loss"),
            "bf16_merged_eval_stepN": ev.get("bf16_merged_stepN", {}).get("eval_loss"),
            "bf16_merged_acc_stepN": ev.get("bf16_merged_stepN", {}).get("eval_token_acc"),
            "batch_digests_match": digest_match,
            "losses": losses,
        }
        summary_rows.append(row)

    summary_out = {
        "preset": preset.name,
        "model": preset.base_model,
        "exl3_repo": preset.exl3_model,
        "dataset": dataset_provenance(dataset_name),
        "bf16_base_eval_step0": eval_data.get("bf16_base_step0"),
        "rows": summary_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_out, indent=2))

    if bf16_step0 is not None:
        print(f"\n[{preset.name}] Untrained BF16 base eval loss ({dataset_name} test split): {bf16_step0:.4f}\n")
    header = (
        f"{'Arm':<14} {'BPW':>5} {'Loaded':>7} {'PeakVRAM':>9} {'Tok/s':>7} {'TTFS':>6} "
        f"{'Trn0..9':>8} {'Trn90..99':>9} {'QEval0':>7} {'QEval100':>8} {'BF16Mrg':>8} {'MrgAcc':>7} {'Digests':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in summary_rows:
        loaded = f"{r['loaded_gib']:.2f}G" if r["loaded_gib"] is not None else "   -   "
        q0 = f"{r['native_eval_step0']:.4f}" if r["native_eval_step0"] is not None else "   -   "
        q100 = f"{r['native_eval_stepN']:.4f}" if r["native_eval_stepN"] is not None else "    -   "
        m100 = f"{r['bf16_merged_eval_stepN']:.4f}" if r["bf16_merged_eval_stepN"] is not None else "    -   "
        macc = f"{r['bf16_merged_acc_stepN']:.1%}" if r["bf16_merged_acc_stepN"] is not None else "   -   "
        print(
            f"{r['arm']:<14} {r['bpw']:>5.2f} {loaded:>7} {r['peak_alloc_gib']:>8.2f}G "
            f"{r['tok_per_s']:>7.1f} {r['ttfs_s']:>5.1f}s "
            f"{r['train_loss_first10']:>8.4f} {r['train_loss_last10']:>9.4f} "
            f"{q0:>7} {q100:>8} {m100:>8} {macc:>7} {str(r['batch_digests_match']):>7}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("prefetch", "run", "eval", "report", "all"):
        p = sub.add_parser(name)
        p.add_argument("--preset", choices=sorted(PRESETS), default="gemma4-26b-moe")
        p.add_argument("--dataset", choices=DATASET_CHOICES, default="ultrachat")
        p.add_argument("--out", type=Path, required=True, help="Scratch output directory on a verified large volume.")
        p.add_argument("--arms", type=str, default="all", help="Comma-separated arm names, or 'all'.")
        p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
        p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
        p.add_argument("--grad-accum", type=int, default=1)
        if name in ("run", "all"):
            p.add_argument("--gpus", type=str, default="0,1", help="Comma-separated GPU IDs for parallel training.")
        if name in ("eval", "all"):
            p.add_argument("--eval-gpu", type=str, default="0", help="Single GPU ID for held-out evaluation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    preset = PRESETS[args.preset]
    arms = select_arms(preset, args.arms)
    if args.cmd in ("prefetch", "all"):
        prefetch_assets(preset, args.out, arms, dataset_name=args.dataset)
    if args.cmd in ("run", "all"):
        gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
        run_parallel_arms(
            preset,
            args.out,
            arms,
            gpus=gpus,
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            dataset_name=args.dataset,
        )
    if args.cmd in ("eval", "all"):
        evaluate_all_arms(preset, args.out, arms, gpu_id=args.eval_gpu, steps=args.steps, dataset_name=args.dataset)
    if args.cmd in ("report", "all"):
        print_report(preset, args.out, arms, dataset_name=args.dataset)


if __name__ == "__main__":
    main()
