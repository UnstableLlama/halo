"""Dual-commit benchmark driver for EXL3 QLoRA across Halo Competition optimization tracks.

Measures ``base_commit`` (BnB 4-bit NF4 QLoRA or dense BF16 LoRA) against ``HEAD`` (EXL3 QLoRA) with identical seed,
data slice, LoRA rank, alpha and target projections through ``scripts/benchmarks/reference/recording.py`` +
``scripts/training/sft.py``. Imports nothing from ``halo`` so it runs cleanly before and across tree exports.

Usage:
    python scripts/benchmarks/exl3_qlora/bench.py list
    python scripts/benchmarks/exl3_qlora/bench.py dry-run all --base f46dfdbb
    python scripts/benchmarks/exl3_qlora/bench.py print-command opt-meta --baseline bnb --seq 2048 --batch 1 --steps 15
    python scripts/benchmarks/exl3_qlora/bench.py run opt-mistral --baseline bnb --base f46dfdbb --repeats 3 --out /tmp/b
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.dont_write_bytecode = True

DEFAULT_DATASET = "HuggingFaceH4/ultrachat_200k@train_sft"
DEFAULT_DATASET_RATIO = 0.02
DEFAULT_SEED = 42
DEFAULT_STEPS = 15
DEFAULT_REPEATS = 3
DEFAULT_TIMEOUT_S = 900
OOM_MARKERS = ("CUDA out of memory", "OutOfMemoryError", "CUBLAS_STATUS_ALLOC_FAILED")


@dataclass(frozen=True)
class TrackSpec:
    """One competition track's matched dense-BF16 baseline and EXL3 QLoRA workload."""

    track: str
    base_model: str
    exl3_model: str
    exl3_revision: str
    is_moe: bool
    lora_r: int
    lora_alpha: int
    lora_target_modules: list[str] | str
    default_points: tuple[str, ...]
    recommended_hardware: str
    extra_config: dict[str, Any] = field(default_factory=dict)
    base_revision: str | None = None
    notes: str = ""


TRACKS: dict[str, TrackSpec] = {
    "opt-gemma": TrackSpec(
        track="opt-gemma",
        base_model="google/gemma-4-26B-A4B-it",
        base_revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        exl3_model="turboderp/gemma-4-26B-A4B-it-exl3",
        exl3_revision="3.10bpw",
        is_moe=True,
        lora_r=8,
        lora_alpha=16,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        default_points=("1024x1", "2048x1", "4096x1", "4096x4"),
        recommended_hardware="1x H100 / H200 / RTX 6000 PRO / B200 / B300",
        extra_config={
            "moe_balancing": "none",
            "attn_implementation": "sdpa",
            "chat_template": "jinja-templates/gemma4/gemma4-chat.jinja",
            "force_chat_template": True,
            "assistant_message_template": "<|turn>model\n",
            "pad_token": "<pad>",
        },
        notes="Gemma 4 26B-A4B: ~52 GiB BF16 -> 12.7 GiB EXL3 (3.10 bpw).",
    ),
    "opt-hf": TrackSpec(
        track="opt-hf",
        base_model="Qwen/Qwen3.5-35B-A3B",
        base_revision="59d61f3ce65a6d9863b86d2e96597125219dc754",
        exl3_model="turboderp/Qwen3.5-35B-A3B-exl3",
        exl3_revision="3.09bpw",
        is_moe=True,
        lora_r=8,
        lora_alpha=16,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        default_points=("1024x1", "2048x1", "4096x1", "4096x4"),
        recommended_hardware="1x H200 / RTX 6000 PRO / B200 / B300",
        extra_config={
            "moe_balancing": "none",
            "attn_implementation": "sdpa",
            "chat_template": "jinja-templates/qwen3/qwen3-multiturn.jinja",
            "force_chat_template": True,
            "assistant_message_template": "<|im_start|>assistant\n",
            "pad_token": "<|endoftext|>",
            "eos_token": "<|im_end|>",
        },
        notes="Qwen3.5-35B-A3B: 67.0 GiB BF16 -> 14.2 GiB EXL3 (3.09 bpw).",
    ),
    "opt-meta": TrackSpec(
        track="opt-meta",
        base_model="meta-models/Muse-Glimmer-30B",
        base_revision="1297fd7dfeac4598948a5d15886968435c81c2b7",
        exl3_model="turboderp/Muse-Glimmer-30B-exl3",
        exl3_revision="SC_3.00bpw_H4",
        is_moe=False,
        lora_r=64,
        lora_alpha=128,
        lora_target_modules=(
            r".*language_model\.layers\.\d+\."
            r"(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
        ),
        default_points=("1024x1", "2048x1", "4096x1", "4096x4"),
        recommended_hardware="1x H100 / H200 / RTX 6000 PRO / B200 / B300",
        extra_config={
            "use_liger_kernel": False,
            "attn_implementation": "sdpa",
            "chat_template": "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
            "force_chat_template": True,
            "assistant_message_template": "<|start|>assistant",
        },
        notes="Muse-Glimmer-30B dense: 55.5 GiB BF16 -> 15.5 GiB EXL3 (3.00 bpw).",
    ),
    "opt-mistral": TrackSpec(
        track="opt-mistral",
        base_model="mistralai/Ministral-3-8B-Instruct-2512-BF16",
        exl3_model="UnstableLlama/Ministral-3-8B-Instruct-2512-exl3",
        exl3_revision="3.15bpw",
        is_moe=False,
        lora_r=32,
        lora_alpha=64,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        default_points=("1024x1", "2048x1", "4096x1", "4096x4"),
        recommended_hardware="1x H100 / H200 / RTX 6000 PRO / B200 / B300",
        extra_config={
            "attn_implementation": "sdpa",
            "chat_template": "jinja-templates/mistral4/mistral4-multiturn.jinja",
            "force_chat_template": True,
            "assistant_message_template": "[/INST]",
            "pad_token": "<pad>",
            "eos_token": "</s>",
        },
        notes="Ministral-3-8B-BF16 direct Hub A/B (Mistral-Small-4-119B also supported via opt-mistral-119b).",
    ),
    "opt-mistral-119b": TrackSpec(
        track="opt-mistral",
        base_model="mistralai/Mistral-Small-4-119B-2603",
        base_revision="a11f36bebf709121056b1dbcc943d1c6afbe494d",
        exl3_model="turboderp/Mistral-Small-4-119B-2603-exl3",
        exl3_revision="3.03bpw",
        is_moe=True,
        lora_r=8,
        lora_alpha=16,
        lora_target_modules=[
            "q_a_proj",
            "q_b_proj",
            "kv_a_proj_with_mqa",
            "kv_b_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        default_points=("1024x1", "2048x1", "4096x1"),
        recommended_hardware="1x H100 / H200 / RTX 6000 PRO / B200 / B300 (EXL3 fits 1 GPU; BF16 needs pre-converted checkpoint + B300/multi-GPU)",
        extra_config={
            "moe_balancing": "none",
            "attn_implementation": "sdpa",
            "chat_template": "jinja-templates/mistral4/mistral4-multiturn.jinja",
            "force_chat_template": True,
            "assistant_message_template": "[/INST]",
            "pad_token": "<pad>",
            "eos_token": "</s>",
        },
        notes="Mistral-Small-4-119B: ~238 GiB BF16 -> 44.1 GiB EXL3 (3.03 bpw), fits 1 GPU.",
    ),
    "opt-gpt-oss": TrackSpec(
        track="opt-gpt-oss",
        base_model="unsloth/gpt-oss-120b-BF16",
        base_revision="859f0c25dc39736936ad8bc7b946095ffd9a4c69",
        exl3_model="turboderp/gpt-oss-120b-exl3",
        exl3_revision="3.00bpw",
        is_moe=True,
        lora_r=8,
        lora_alpha=16,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        default_points=("1024x1", "2048x1", "4096x1"),
        recommended_hardware="1x B300 (288 GB fits both 240 GiB BF16 and 44.2 GiB EXL3 on 1 GPU)",
        extra_config={
            "moe_balancing": "none",
            "reset_sinks": True,
            "attn_implementation": "flash_attention_2",
            "chat_template": "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja",
            "force_chat_template": True,
            "assistant_message_template": "<|start|>assistant<|channel|>final<|message|>",
        },
        notes="gpt-oss-120b: ~240 GiB BF16 -> 44.2 GiB EXL3 (3.00 bpw) with clamped SwiGLU + biases.",
    ),
    "opt-nemotron": TrackSpec(
        track="opt-nemotron",
        base_model="nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
        base_revision="fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe",
        exl3_model="turboderp/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-exl3",
        exl3_revision="sc_3.23bpw",
        is_moe=True,
        lora_r=8,
        lora_alpha=16,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "up_proj", "down_proj"],
        default_points=("1024x1", "2048x1", "4096x1"),
        recommended_hardware="1x B300 (288 GB fits both ~240 GiB BF16 and 48.4 GiB EXL3 on 1 GPU)",
        extra_config={
            "text_only_model": True,
            "moe_balancing": "none",
            "attn_implementation": "sdpa",
            "assistant_message_template": "<|im_start|>assistant\n",
            "pad_token": "<unk>",
        },
        notes="Nemotron-3.5-Super-VL-120B-A12B (text_only_model): ~240 GiB BF16 -> 48.4 GiB EXL3 (3.23 bpw).",
    ),
}


BASELINE_CHOICES = ("auto", "bnb", "bf16")


def resolve_baseline_mode(spec: TrackSpec, baseline: str) -> str:
    """Resolve ``auto`` to ``bnb`` on dense models (direct 4-bit QLoRA comparison) and ``bf16`` on MoEs."""
    if baseline == "auto":
        return "bf16" if spec.is_moe else "bnb"
    if baseline not in ("bnb", "bf16"):
        raise ValueError(f"Unsupported baseline {baseline!r}; expected one of {BASELINE_CHOICES}.")
    return baseline


def build_run_config(
    spec: TrackSpec,
    *,
    use_exl3: bool,
    baseline: str = "bf16",
    seq: int,
    batch: int,
    steps: int,
    output_dir: str,
    attn_implementation: str | None = None,
    seed: int = DEFAULT_SEED,
    dataset: str = DEFAULT_DATASET,
    dataset_ratio: float = DEFAULT_DATASET_RATIO,
) -> dict[str, Any]:
    """Halo 1.3.1 SFT YAML config dict valid on BOTH ``base_commit`` and ``HEAD`` (zero EXL3-only keys)."""
    resolved_baseline = resolve_baseline_mode(spec, baseline)
    use_bnb = not use_exl3 and resolved_baseline == "bnb"
    cfg: dict[str, Any] = {
        "model_name_or_path": spec.exl3_model if use_exl3 else spec.base_model,
        **(
            {"model_revision": spec.exl3_revision}
            if use_exl3
            else ({"model_revision": spec.base_revision} if spec.base_revision else {})
        ),
        **spec.extra_config,
        **({"load_in_4bit": True, "use_bnb_nested_quant": True, "bnb_4bit_quant_type": "nf4"} if use_bnb else {}),
        "use_grouped_gemm": spec.is_moe and not use_exl3 and not use_bnb,
        "use_peft": True,
        "lora_r": spec.lora_r,
        "lora_alpha": spec.lora_alpha,
        "lora_target_modules": spec.lora_target_modules,
        "dataset": [dataset],
        "dataset_ratio": [dataset_ratio],
        "conversation_field": "messages",
        "test_size": 0.01,
        "max_length": seq,
        "packing": True,
        "train_on_completions_only": True,
        "remove_unused_columns": False,
        "per_device_train_batch_size": batch,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "max_steps": steps,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "train_sampling_strategy": "sequential",
        "optim": "adamw_torch_fused",
        "learning_rate": 1.0e-4,
        "lr_scheduler_type": "constant",
        "warmup_steps": 0,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "seed": seed,
        "data_seed": seed,
        "save_strategy": "no",
        "eval_strategy": "no",
        "output_dir": output_dir,
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "dataloader_num_workers": 2,
        "enable_efficiency_metrics": True,
    }
    if attn_implementation is not None:
        cfg["attn_implementation"] = attn_implementation
    return cfg


def build_dual_commit_command(
    spec: TrackSpec,
    *,
    baseline: str = "auto",
    seq: int,
    batch: int,
    steps: int,
    attn_implementation: str | None = None,
    seed: int = DEFAULT_SEED,
) -> str:
    """One self-contained shell command that runs identically on ``base_commit`` (BnB 4-bit or dense BF16 LoRA) and
    ``HEAD`` (EXL3 QLoRA) using ONLY scripts and config keys present on ``base_commit``."""
    base_mode = resolve_baseline_mode(spec, baseline)
    base_cfg = build_run_config(
        spec,
        use_exl3=False,
        baseline=base_mode,
        seq=seq,
        batch=batch,
        steps=steps,
        output_dir="__OUT_DIR__",
        attn_implementation=attn_implementation,
        seed=seed,
    )
    exl3_cfg = build_run_config(
        spec,
        use_exl3=True,
        baseline=base_mode,
        seq=seq,
        batch=batch,
        steps=steps,
        output_dir="__OUT_DIR__",
        attn_implementation=attn_implementation,
        seed=seed,
    )
    payload = json.dumps({"base": base_cfg, "exl3": exl3_cfg, "base_mode": base_mode}, separators=(",", ":"))
    inline = (
        "import importlib.util,json,os,subprocess,sys,tempfile,yaml; "
        f"p=json.loads({payload!r}); "
        "exl3=importlib.util.find_spec('halo.kernels.exl3') is not None; "
        "d=tempfile.mkdtemp(prefix='halo_exl3_bench_'); "
        "c=p['exl3' if exl3 else 'base']; c['output_dir']=os.path.join(d,'out'); "
        "cp=os.path.join(d,'cfg.yaml'); rp=os.path.join(d,'rec.json'); "
        "open(cp,'w').write(yaml.safe_dump(c,sort_keys=False)); "
        "env={**os.environ,'REF_OUT':rp,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}; "
        "rc=subprocess.call([sys.executable,'scripts/benchmarks/reference/recording.py','scripts/training/sft.py',cp],env=env); "
        "r=json.load(open(rp)) if rc==0 and os.path.isfile(rp) else {}; "
        "print('EXL3_BENCH_RESULT',json.dumps({'mode':'exl3' if exl3 else p['base_mode'],'rc':rc,"
        "'peak_mem_allocated_gib':r.get('peak_mem_allocated_gib'),"
        "'peak_mem_reserved_gib':r.get('peak_mem_reserved_gib'),"
        "'tokens_per_second_per_gpu':r.get('tokens_per_second_per_gpu'),"
        "'time_to_first_step_s':r.get('time_to_first_step_s'),"
        "'losses':r.get('losses')},separators=(',',':'))); "
        "sys.exit(rc)"
    )
    return f"python -c {shlex.quote(inline)}"


def _parse_point(text: str) -> tuple[int, int]:
    seq_s, sep, batch_s = text.lower().partition("x")
    if not sep:
        raise ValueError(f"Point {text!r} must be '<seq>x<batch>' (e.g. '2048x1').")
    return int(seq_s), int(batch_s)


def _export_base_tree(base_commit: str, dest: Path) -> Path:
    if (dest / ".exported").is_file():
        return dest
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, exist_ok=True)
    archive = subprocess.Popen(["git", "archive", base_commit], cwd=REPO_ROOT, stdout=subprocess.PIPE)
    extract = subprocess.Popen(["tar", "-x", "-C", str(dest)], stdin=archive.stdout)
    assert archive.stdout is not None
    archive.stdout.close()
    rc_tar = extract.wait()
    rc_git = archive.wait()
    if rc_git != 0 or rc_tar != 0:
        raise RuntimeError(f"Failed to export base commit {base_commit} (git={rc_git}, tar={rc_tar}).")
    (dest / ".exported").write_text(base_commit + "\n")
    return dest


def _run_launch(
    tree: Path,
    cfg: dict[str, Any],
    run_dir: Path,
    timeout_s: float,
) -> tuple[str, dict[str, Any] | None]:
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / "config.yaml"
    rec_path = run_dir / "recording.json"
    log_path = run_dir / "launch.log"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    rec_path.unlink(missing_ok=True)
    env = {
        **os.environ,
        "PYTHONPATH": str(tree),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "REF_OUT": str(rec_path),
    }
    cmd = [sys.executable, "scripts/benchmarks/reference/recording.py", "scripts/training/sft.py", str(cfg_path)]
    started = time.monotonic()
    with log_path.open("w") as log:
        try:
            proc = subprocess.run(cmd, cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return "timed_out", None
    wall = round(time.monotonic() - started, 2)
    if proc.returncode == 0 and rec_path.is_file():
        rec = json.loads(rec_path.read_text())
        rec["wall_seconds"] = wall
        return "fits", rec
    text = log_path.read_text(errors="replace")
    if any(marker in text for marker in OOM_MARKERS):
        return "oom", None
    return f"failed(rc={proc.returncode})", None


def cmd_list(_args: argparse.Namespace) -> int:
    print(f"{'preset':<18}{'track':<14}{'base_model':<52}{'exl3_model @ rev'}")
    for key, spec in TRACKS.items():
        print(f"{key:<18}{spec.track:<14}{spec.base_model:<52}{spec.exl3_model} @ {spec.exl3_revision}")
    return 0


def cmd_print_command(args: argparse.Namespace) -> int:
    spec = TRACKS[args.preset]
    print(
        build_dual_commit_command(
            spec,
            baseline=args.baseline,
            seq=args.seq,
            batch=args.batch,
            steps=args.steps,
            attn_implementation=args.attn,
            seed=args.seed,
        )
    )
    return 0


def _validate_yamls_on_tree(tree: Path, configs: list[dict[str, Any]]) -> None:
    """Parse ``configs`` through ``tree``'s own HaloArgumentParser in a single clean CPU subprocess."""
    if not configs:
        return
    with tempfile.TemporaryDirectory(prefix="halo_exl3_yaml_check_") as tmp:
        paths: list[str] = []
        for idx, cfg in enumerate(configs):
            check_cfg = {**cfg, "use_cpu": True, "bf16": False}
            path = Path(tmp) / f"cfg_{idx}.yaml"
            path.write_text(yaml.safe_dump(check_cfg, sort_keys=False))
            paths.append(str(path))
        snippet = (
            "import sys; "
            "from trl import SFTConfig; "
            "from halo.configs.parallelism_arguments import ParallelismArguments; "
            "from halo.configs.parser import HaloArgumentParser; "
            "from halo.configs.script_arguments import ModelArguments; "
            "from halo.configs.sft import SFTScriptArguments; "
            "p = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)); "
            "[p.parse_yaml_file(f) for f in sys.argv[1:]]"
        )
        env = {**os.environ, "PYTHONPATH": str(tree), "CUDA_VISIBLE_DEVICES": ""}
        proc = subprocess.run(
            [sys.executable, "-c", snippet, *paths], cwd=tree, env=env, capture_output=True, text=True
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Config parse failed on {tree}:\n{proc.stderr or proc.stdout}")


def cmd_dry_run(args: argparse.Namespace) -> int:
    """Validate that both generated configs parse cleanly through Halo's strict parser (CPU-only)."""
    presets = list(TRACKS) if args.preset == "all" else [args.preset]
    base_tree: Path | None = None
    tmp_base: tempfile.TemporaryDirectory[str] | None = None
    if args.base:
        base_commit = subprocess.check_output(["git", "rev-parse", args.base], cwd=REPO_ROOT, text=True).strip()
        tmp_base = tempfile.TemporaryDirectory(prefix="halo_exl3_base_dryrun_")
        base_tree = _export_base_tree(base_commit, Path(tmp_base.name) / base_commit[:12])
    try:
        by_tree: dict[Path, list[tuple[str, str, dict[str, Any]]]] = {}
        for name in presets:
            spec = TRACKS[name]
            seq, batch = _parse_point(spec.default_points[0])
            base_modes = ("bf16", "bnb") if args.baseline == "all" else (resolve_baseline_mode(spec, args.baseline),)
            checks: list[tuple[str, bool, str, Path]] = [
                (f"base({mode})", False, mode, base_tree or REPO_ROOT) for mode in base_modes
            ]
            checks.append(("head(exl3)", True, "bf16", REPO_ROOT))
            for label, use_exl3, base_mode, tree in checks:
                cfg = build_run_config(
                    spec,
                    use_exl3=use_exl3,
                    baseline=base_mode,
                    seq=seq,
                    batch=batch,
                    steps=args.steps,
                    output_dir="/tmp/exl3_dryrun_out",
                )
                by_tree.setdefault(tree, []).append((name, label, cfg))
        for tree, entries in by_tree.items():
            _validate_yamls_on_tree(tree, [cfg for _, _, cfg in entries])
            for name, label, cfg in entries:
                print(
                    f"[dry-run] {name:<16} {label:<10} OK -> {cfg['model_name_or_path']} "
                    f"(use_grouped_gemm={cfg['use_grouped_gemm']}, load_in_4bit={cfg.get('load_in_4bit', False)})"
                )
    finally:
        if tmp_base is not None:
            tmp_base.cleanup()
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    spec = TRACKS[args.preset]
    base_mode = resolve_baseline_mode(spec, args.baseline)
    if args.repeats < 1:
        raise SystemExit("--repeats must be >= 1")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    base_commit = subprocess.check_output(["git", "rev-parse", args.base], cwd=REPO_ROOT, text=True).strip()
    head_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    base_tree = _export_base_tree(base_commit, out / "base_tree" / base_commit[:12])

    points = [_parse_point(p) for p in (args.points.split(",") if args.points else spec.default_points)]
    summary_points: list[dict[str, Any]] = []

    for p_idx, (seq, batch) in enumerate(points):
        point_key = f"{seq}x{batch}"
        sides_data: dict[str, list[dict[str, Any] | None]] = {"base": [], "head": []}
        outcomes: dict[str, list[str]] = {"base": [], "head": []}
        for rep in range(args.repeats):
            order = ("base", "head") if (p_idx + rep) % 2 == 0 else ("head", "base")
            for side in order:
                tree = base_tree if side == "base" else REPO_ROOT
                run_dir = out / point_key / f"{side}-{rep + 1}"
                cfg = build_run_config(
                    spec,
                    use_exl3=(side == "head"),
                    baseline=base_mode,
                    seq=seq,
                    batch=batch,
                    steps=args.steps,
                    output_dir=str(run_dir / "trainer_out"),
                    attn_implementation=args.attn,
                    seed=args.seed,
                )
                side_tag = f"base({base_mode})" if side == "base" else "head(exl3)"
                print(f"[bench] {args.preset} {point_key} {side_tag}-{rep + 1} ...", flush=True)
                status, rec = _run_launch(tree, cfg, run_dir, args.timeout)
                outcomes[side].append(status)
                sides_data[side].append(rec)
                if rec:
                    print(
                        f"        {status}: peak_alloc={rec['peak_mem_allocated_gib']:.2f} GiB "
                        f"peak_res={rec['peak_mem_reserved_gib']:.2f} GiB "
                        f"tok/s={rec['tokens_per_second_per_gpu']:.1f} "
                        f"ttfs={rec['time_to_first_step_s']:.1f}s "
                        f"loss1={rec['losses'][0]:.4f}",
                        flush=True,
                    )
                else:
                    print(f"        {status}", flush=True)

        def _med(side: str, key: str, data: dict[str, list[dict[str, Any] | None]] = sides_data) -> float | None:
            vals = [r[key] for r in data[side] if r is not None and r.get(key) is not None]
            return round(statistics.median(vals), 3) if vals else None

        summary_points.append(
            {
                "label": f"seq {seq}, batch {batch}",
                "key": point_key,
                "base_outcomes": outcomes["base"],
                "head_outcomes": outcomes["head"],
                "baseline_peak_alloc_gib": _med("base", "peak_mem_allocated_gib"),
                "value_peak_alloc_gib": _med("head", "peak_mem_allocated_gib"),
                "baseline_peak_res_gib": _med("base", "peak_mem_reserved_gib"),
                "value_peak_res_gib": _med("head", "peak_mem_reserved_gib"),
                "baseline_tok_s": _med("base", "tokens_per_second_per_gpu"),
                "value_tok_s": _med("head", "tokens_per_second_per_gpu"),
                "baseline_ttfs_s": _med("base", "time_to_first_step_s"),
                "value_ttfs_s": _med("head", "time_to_first_step_s"),
            }
        )

    report = {
        "preset": args.preset,
        "track": spec.track,
        "baseline_mode": base_mode,
        "base_model": spec.base_model,
        "exl3_model": f"{spec.exl3_model}@{spec.exl3_revision}",
        "base_commit": base_commit,
        "head_commit": head_commit,
        "repeats": args.repeats,
        "steps": args.steps,
        "seed": args.seed,
        "points": summary_points,
    }
    (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[bench] wrote {out / 'result.json'}")
    print(yaml.safe_dump(report, sort_keys=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EXL3 QLoRA vs BF16 LoRA competition benchmark runner.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List supported competition track presets.")

    p_cmd = sub.add_parser("print-command", help="Print the single dual-commit run.command for submission.yaml.")
    p_cmd.add_argument("preset", choices=sorted(TRACKS))
    p_cmd.add_argument("--baseline", choices=BASELINE_CHOICES, default="auto")
    p_cmd.add_argument("--seq", type=int, default=2048)
    p_cmd.add_argument("--batch", type=int, default=1)
    p_cmd.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p_cmd.add_argument("--attn", default=None)
    p_cmd.add_argument("--seed", type=int, default=DEFAULT_SEED)

    p_dry = sub.add_parser("dry-run", help="Validate generated configs through Halo's strict parser (CPU-only).")
    p_dry.add_argument("preset", choices=["all", *sorted(TRACKS)], default="all", nargs="?")
    p_dry.add_argument("--baseline", choices=("all", *BASELINE_CHOICES), default="all")
    p_dry.add_argument(
        "--base", default=None, help="Optional base commit to export and validate base configs against."
    )
    p_dry.add_argument("--steps", type=int, default=DEFAULT_STEPS)

    p_run = sub.add_parser("run", help="Run interleaved base_commit vs HEAD benchmarks and write result.json.")
    p_run.add_argument("preset", choices=sorted(TRACKS))
    p_run.add_argument("--baseline", choices=BASELINE_CHOICES, default="auto")
    p_run.add_argument(
        "--base", required=True, help="Base commit hash (e.g. f46dfdbb0bd1217101ed308fd449485d0602d01e)."
    )
    p_run.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    p_run.add_argument("--points", default=None, help="Comma-separated <seq>x<batch> list (default: preset sweep).")
    p_run.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p_run.add_argument("--attn", default=None)
    p_run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_run.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    p_run.add_argument("--out", required=True, help="Output directory for logs and result.json.")

    args = parser.parse_args(argv)
    if args.command == "list":
        return cmd_list(args)
    if args.command == "print-command":
        return cmd_print_command(args)
    if args.command == "dry-run":
        return cmd_dry_run(args)
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
