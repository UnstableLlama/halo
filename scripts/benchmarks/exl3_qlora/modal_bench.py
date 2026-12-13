"""Modal serverless GPU runner for EXL3 QLoRA verification and multi-track Halo benchmarks.

Executes inside Halo's official prebuilt ECR images (``halo:blackwell-1.3.1`` on B200/B300/RTX PRO 6000 and
``halo:hopper-1.3.1`` on H100/H200) over a persistent Modal Volume v2 cache, cloning an exact git bundle of the local
checkout so ``base_commit`` and ``HEAD`` are measured back-to-back in an isolated, unauthenticated (zero ``HF_TOKEN``)
environment matching the competition judge harness.

Examples:
    modal run scripts/benchmarks/exl3_qlora/modal_bench.py --action smoke --gpu both
    modal run scripts/benchmarks/exl3_qlora/modal_bench.py --action track --gpu B200 \
        --presets opt-gemma,opt-hf,opt-meta,opt-mistral --repeats 3
    modal run scripts/benchmarks/exl3_qlora/modal_bench.py --action track --gpu B300 \
        --presets opt-gpt-oss,opt-nemotron,opt-mistral-119b --repeats 3
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

DEFAULT_BASE_COMMIT = "f46dfdbb0bd1217101ed308fd449485d0602d01e"
VOLUME_MOUNT = "/mnt/halo"

BLACKWELL_IMAGE_URI = "public.ecr.aws/whitecircle/halo:blackwell-1.3.1"
HOPPER_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"

BLACKWELL_IMAGE = modal.Image.from_registry(BLACKWELL_IMAGE_URI).entrypoint([])
HOPPER_IMAGE = modal.Image.from_registry(HOPPER_IMAGE_URI).entrypoint([])

VOLUME = modal.Volume.from_name("halo-exl3-bench", create_if_missing=True, version=2)
app = modal.App("halo-exl3-competition-bench")

EXL3_CPU_TESTS = (
    "tests/cpu/kernels/test_exl3_trellis.py",
    "tests/cpu/kernels/test_exl3_linear.py",
    "tests/cpu/kernels/test_exl3_experts.py",
    "tests/cpu/model_loading/test_exl3_quantizer.py",
    "tests/cpu/model_loading/test_exl3_expert_banks.py",
    "tests/cpu/model_loading/test_exl3_expert_lora.py",
    "tests/cpu/model_loading/test_exl3_halo_load.py",
)
EXL3_SINGLE_GPU_TESTS = (
    "tests/gpu/kernels/test_exl3_trellis_decode.py",
    "tests/gpu/kernels/test_exl3_block_rotation.py",
    "tests/gpu/kernels/test_exl3_expert_bank.py",
)
EXL3_TWO_GPU_TEST = "tests/gpu/trainers/lora/test_exl3_bank_lora_grad_sync.py"


def build_git_bundle(base_commit: str) -> tuple[bytes, str, str]:
    """Create an in-memory git bundle containing ``base_commit`` and ``HEAD``."""
    repo_root = Path(__file__).resolve().parents[3]
    resolved_base = subprocess.check_output(["git", "rev-parse", base_commit], cwd=repo_root, text=True).strip()
    resolved_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
    with tempfile.TemporaryDirectory(prefix="halo_modal_bundle_") as tmp:
        bundle_path = Path(tmp) / "repo.bundle"
        subprocess.run(
            ["git", "bundle", "create", str(bundle_path), "--all"],
            cwd=repo_root,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return bundle_path.read_bytes(), resolved_base, resolved_head


def _prepare_remote_checkout(repo_bundle: bytes, base_commit: str, head_commit: str) -> tuple[Path, dict[str, str]]:
    """Clone ``repo_bundle`` inside the container and build a clean zero-token environment."""
    for subdir in ("hf", "hf/datasets", "tmp", "data", "results"):
        (Path(VOLUME_MOUNT) / subdir).mkdir(parents=True, exist_ok=True)

    work_root = Path(tempfile.mkdtemp(prefix="halo_exl3_remote_"))
    bundle_file = work_root / "repo.bundle"
    checkout_dir = work_root / "checkout"
    bundle_file.write_bytes(repo_bundle)

    subprocess.run(["git", "clone", "--quiet", str(bundle_file), str(checkout_dir)], check=True)
    subprocess.run(["git", "checkout", "--quiet", "--detach", head_commit], cwd=checkout_dir, check=True)
    subprocess.run(["git", "cat-file", "-e", f"{base_commit}^{{commit}}"], cwd=checkout_dir, check=True)

    clean_env = {
        k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "WANDB_API_KEY")
    }
    env = {
        **clean_env,
        "PYTHONPATH": str(checkout_dir),
        "HF_HOME": f"{VOLUME_MOUNT}/hf",
        "HF_DATASETS_CACHE": f"{VOLUME_MOUNT}/hf/datasets",
        "TMPDIR": f"{VOLUME_MOUNT}/tmp",
        "HALO_DATA_ROOT": f"{VOLUME_MOUNT}/data",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTHONUNBUFFERED": "1",
    }
    return checkout_dir, env


def _execute_smoke(repo_bundle: bytes, base_commit: str, head_commit: str, arch_label: str) -> dict[str, Any]:
    """Run hardware inspection plus EXL3 CPU, 1-GPU, and (when 2 GPUs are present) 2-GPU DDP gradient-sync tests."""
    started = time.monotonic()
    checkout_dir, env = _prepare_remote_checkout(repo_bundle, base_commit, head_commit)
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap", "--format=csv,noheader"],
            text=True,
        ).strip()
        gpu_lines = [line.strip() for line in smi.splitlines() if line.strip()]
        print(f"[smoke:{arch_label}] GPUs ({len(gpu_lines)}):\n{smi}", flush=True)

        steps_run: list[dict[str, Any]] = []
        commands: list[tuple[str, list[str]]] = [
            ("cpu_exl3_pytest", ["pytest", "-q", *EXL3_CPU_TESTS]),
            (
                "bench_dry_run",
                ["python", "scripts/benchmarks/exl3_qlora/bench.py", "dry-run", "all", "--base", base_commit],
            ),
            *((f"gpu_1x_{Path(script).stem}", ["python", script]) for script in EXL3_SINGLE_GPU_TESTS),
        ]
        if len(gpu_lines) >= 2:
            commands.append(
                ("gpu_2x_bank_lora_grad_sync", ["torchrun", "--nproc_per_node=2", EXL3_TWO_GPU_TEST]),
            )

        for label, cmd in commands:
            t0 = time.monotonic()
            print(f"[smoke:{arch_label}] START {label}: {' '.join(cmd)}", flush=True)
            proc = subprocess.run(cmd, cwd=checkout_dir, env=env, capture_output=True, text=True, check=False)
            elapsed = round(time.monotonic() - t0, 2)
            output_tail = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-25:])
            print(f"[smoke:{arch_label}] DONE  {label} rc={proc.returncode} ({elapsed}s)\n{output_tail}", flush=True)
            steps_run.append({"step": label, "returncode": proc.returncode, "seconds": elapsed, "tail": output_tail})
            if proc.returncode != 0:
                raise RuntimeError(f"Smoke step {label} failed on {arch_label} (rc={proc.returncode}):\n{output_tail}")

        return {
            "arch": arch_label,
            "gpus": gpu_lines,
            "head_commit": head_commit,
            "base_commit": base_commit,
            "total_seconds": round(time.monotonic() - started, 2),
            "steps": steps_run,
        }
    finally:
        shutil.rmtree(checkout_dir.parent, ignore_errors=True)


def _execute_track_benchmark(
    repo_bundle: bytes,
    base_commit: str,
    head_commit: str,
    gpu_label: str,
    preset: str,
    baseline: str,
    repeats: int,
    steps: int,
    points: str,
    timeout_s: float,
) -> dict[str, Any]:
    """Run ``bench.py run`` for one preset inside an isolated Modal container and persist ``result.json``."""
    started = time.monotonic()
    checkout_dir, env = _prepare_remote_checkout(repo_bundle, base_commit, head_commit)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    remote_out = Path(VOLUME_MOUNT) / "results" / gpu_label.lower() / f"{preset}-{baseline}-{stamp}"
    remote_out.mkdir(parents=True, exist_ok=True)
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
        print(f"[track:{gpu_label}:{preset}] GPU: {smi}", flush=True)

        cmd = [
            "python",
            "-u",
            "scripts/benchmarks/exl3_qlora/bench.py",
            "run",
            preset,
            "--baseline",
            baseline,
            "--base",
            base_commit,
            "--repeats",
            str(repeats),
            "--steps",
            str(steps),
            "--timeout",
            str(timeout_s),
            "--out",
            str(remote_out),
        ]
        if points:
            cmd.extend(["--points", points])

        proc = subprocess.run(cmd, cwd=checkout_dir, env=env, check=False)
        VOLUME.commit()
        result_file = remote_out / "result.json"
        if proc.returncode != 0 or not result_file.is_file():
            raise RuntimeError(f"bench.py failed for {preset} on {gpu_label} (rc={proc.returncode})")

        report = json.loads(result_file.read_text())
        report["modal_gpu_label"] = gpu_label
        report["nvidia_smi"] = smi
        report["remote_out"] = str(remote_out)
        report["wall_minutes"] = round((time.monotonic() - started) / 60.0, 2)
        result_file.write_text(json.dumps(report, indent=2) + "\n")
        VOLUME.commit()
        return report
    finally:
        shutil.rmtree(checkout_dir.parent, ignore_errors=True)


@app.function(image=BLACKWELL_IMAGE, gpu="B200:2", volumes={VOLUME_MOUNT: VOLUME}, timeout=1800)
def smoke_blackwell_2gpu(repo_bundle: bytes, base_commit: str, head_commit: str) -> dict[str, Any]:
    return _execute_smoke(repo_bundle, base_commit, head_commit, "B200x2-Blackwell")


@app.function(image=HOPPER_IMAGE, gpu="H200:2", volumes={VOLUME_MOUNT: VOLUME}, timeout=1800)
def smoke_hopper_2gpu(repo_bundle: bytes, base_commit: str, head_commit: str) -> dict[str, Any]:
    return _execute_smoke(repo_bundle, base_commit, head_commit, "H200x2-Hopper")


@app.function(image=BLACKWELL_IMAGE, gpu="B200", volumes={VOLUME_MOUNT: VOLUME}, timeout=4 * 3600)
def track_b200(
    repo_bundle: bytes,
    base_commit: str,
    head_commit: str,
    preset: str,
    baseline: str,
    repeats: int,
    steps: int,
    points: str,
    timeout_s: float,
) -> dict[str, Any]:
    return _execute_track_benchmark(
        repo_bundle, base_commit, head_commit, "B200", preset, baseline, repeats, steps, points, timeout_s
    )


@app.function(image=BLACKWELL_IMAGE, gpu="B300", volumes={VOLUME_MOUNT: VOLUME}, timeout=4 * 3600)
def track_b300(
    repo_bundle: bytes,
    base_commit: str,
    head_commit: str,
    preset: str,
    baseline: str,
    repeats: int,
    steps: int,
    points: str,
    timeout_s: float,
) -> dict[str, Any]:
    return _execute_track_benchmark(
        repo_bundle, base_commit, head_commit, "B300", preset, baseline, repeats, steps, points, timeout_s
    )


@app.function(image=HOPPER_IMAGE, gpu="H200", volumes={VOLUME_MOUNT: VOLUME}, timeout=4 * 3600)
def track_h200(
    repo_bundle: bytes,
    base_commit: str,
    head_commit: str,
    preset: str,
    baseline: str,
    repeats: int,
    steps: int,
    points: str,
    timeout_s: float,
) -> dict[str, Any]:
    return _execute_track_benchmark(
        repo_bundle, base_commit, head_commit, "H200", preset, baseline, repeats, steps, points, timeout_s
    )


@app.function(image=HOPPER_IMAGE, gpu="H100", volumes={VOLUME_MOUNT: VOLUME}, timeout=4 * 3600)
def track_h100(
    repo_bundle: bytes,
    base_commit: str,
    head_commit: str,
    preset: str,
    baseline: str,
    repeats: int,
    steps: int,
    points: str,
    timeout_s: float,
) -> dict[str, Any]:
    return _execute_track_benchmark(
        repo_bundle, base_commit, head_commit, "H100", preset, baseline, repeats, steps, points, timeout_s
    )


@app.function(image=BLACKWELL_IMAGE, gpu="RTX-PRO-6000", volumes={VOLUME_MOUNT: VOLUME}, timeout=4 * 3600)
def track_rtx6000(
    repo_bundle: bytes,
    base_commit: str,
    head_commit: str,
    preset: str,
    baseline: str,
    repeats: int,
    steps: int,
    points: str,
    timeout_s: float,
) -> dict[str, Any]:
    return _execute_track_benchmark(
        repo_bundle, base_commit, head_commit, "RTX-6000-PRO", preset, baseline, repeats, steps, points, timeout_s
    )


TRACK_RUNNERS = {
    "B200": track_b200,
    "B300": track_b300,
    "H200": track_h200,
    "H100": track_h100,
    "RTX-PRO-6000": track_rtx6000,
}
B300_REQUIRED_PRESETS = frozenset({"opt-gpt-oss", "opt-nemotron", "opt-mistral-119b"})


def _execute_bitrate_sweep(
    repo_bundle: bytes,
    base_commit: str,
    head_commit: str,
    gpu_label: str,
    preset: str,
    dataset: str,
    steps: int,
    batch_size: int,
    grad_accum: int,
    arms: str,
    gpus: str,
    remote_out_dir: str = "",
) -> dict[str, Any]:
    """Run ``bitrate_sweep.py all`` inside a Modal container and persist ``summary.json`` + ``eval_results.json``."""
    started = time.monotonic()
    checkout_dir, env = _prepare_remote_checkout(repo_bundle, base_commit, head_commit)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    remote_out = (
        Path(remote_out_dir)
        if remote_out_dir
        else Path(VOLUME_MOUNT) / "sweeps" / gpu_label.lower() / f"{preset}-{dataset}-{stamp}"
    )
    remote_out.mkdir(parents=True, exist_ok=True)
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        print(f"[sweep:{gpu_label}:{preset}] GPUs:\n{smi}", flush=True)
        cmd = [
            "python",
            "-u",
            "scripts/benchmarks/exl3_qlora/bitrate_sweep.py",
            "all",
            "--preset",
            preset,
            "--dataset",
            dataset,
            "--out",
            str(remote_out),
            "--gpus",
            gpus,
            "--eval-gpu",
            "0",
            "--steps",
            str(steps),
            "--batch-size",
            str(batch_size),
            "--grad-accum",
            str(grad_accum),
            "--arms",
            arms,
        ]
        proc = subprocess.run(cmd, cwd=checkout_dir, env=env, check=False)
        VOLUME.commit()
        summary_file = remote_out / "summary.json"
        if proc.returncode != 0 or not summary_file.is_file():
            raise RuntimeError(f"bitrate_sweep.py failed for {preset} on {gpu_label} (rc={proc.returncode})")
        summary = json.loads(summary_file.read_text())
        summary["modal_gpu_label"] = gpu_label
        summary["nvidia_smi"] = smi
        summary["remote_out"] = str(remote_out)
        summary["wall_minutes"] = round((time.monotonic() - started) / 60.0, 2)
        summary_file.write_text(json.dumps(summary, indent=2) + "\n")
        VOLUME.commit()
        return summary
    finally:
        shutil.rmtree(checkout_dir.parent, ignore_errors=True)


@app.function(
    image=BLACKWELL_IMAGE, gpu="B200:2", volumes={VOLUME_MOUNT: VOLUME}, ephemeral_disk=524288, timeout=6 * 3600
)
def sweep_b200x2(
    repo_bundle: bytes,
    base_commit: str,
    head_commit: str,
    preset: str,
    dataset: str,
    steps: int,
    batch_size: int,
    grad_accum: int = 1,
    arms: str = "all",
    remote_out_dir: str = "",
) -> dict[str, Any]:
    return _execute_bitrate_sweep(
        repo_bundle,
        base_commit,
        head_commit,
        "B200x2",
        preset,
        dataset,
        steps,
        batch_size,
        grad_accum,
        arms,
        "0,1",
        remote_out_dir,
    )


@app.function(
    image=HOPPER_IMAGE, gpu="H200:2", volumes={VOLUME_MOUNT: VOLUME}, ephemeral_disk=524288, timeout=6 * 3600
)
def sweep_h200x2(
    repo_bundle: bytes,
    base_commit: str,
    head_commit: str,
    preset: str,
    dataset: str,
    steps: int,
    batch_size: int,
    grad_accum: int = 1,
    arms: str = "all",
    remote_out_dir: str = "",
) -> dict[str, Any]:
    return _execute_bitrate_sweep(
        repo_bundle,
        base_commit,
        head_commit,
        "H200x2",
        preset,
        dataset,
        steps,
        batch_size,
        grad_accum,
        arms,
        "0,1",
        remote_out_dir,
    )


@app.function(
    image=BLACKWELL_IMAGE, gpu="B300", volumes={VOLUME_MOUNT: VOLUME}, ephemeral_disk=524288, timeout=6 * 3600
)
def sweep_b300(
    repo_bundle: bytes,
    base_commit: str,
    head_commit: str,
    preset: str,
    dataset: str,
    steps: int,
    batch_size: int,
    grad_accum: int = 1,
    arms: str = "all",
    remote_out_dir: str = "",
) -> dict[str, Any]:
    return _execute_bitrate_sweep(
        repo_bundle,
        base_commit,
        head_commit,
        "B300",
        preset,
        dataset,
        steps,
        batch_size,
        grad_accum,
        arms,
        "0",
        remote_out_dir,
    )


@app.function(
    image=BLACKWELL_IMAGE, gpu="B300:2", volumes={VOLUME_MOUNT: VOLUME}, ephemeral_disk=524288, timeout=6 * 3600
)
def sweep_b300x2(
    repo_bundle: bytes,
    base_commit: str,
    head_commit: str,
    preset: str,
    dataset: str,
    steps: int,
    batch_size: int,
    grad_accum: int = 1,
    arms: str = "all",
    remote_out_dir: str = "",
) -> dict[str, Any]:
    return _execute_bitrate_sweep(
        repo_bundle,
        base_commit,
        head_commit,
        "B300x2",
        preset,
        dataset,
        steps,
        batch_size,
        grad_accum,
        arms,
        "0,1",
        remote_out_dir,
    )


SWEEP_RUNNERS = {
    "B200X2": sweep_b200x2,
    "H200X2": sweep_h200x2,
    "B300": sweep_b300,
    "B300X2": sweep_b300x2,
}


@app.local_entrypoint()
def main(
    action: str = "smoke",
    gpu: str = "both",
    presets: str = "opt-gemma",
    baseline: str = "auto",
    dataset: str = "ultrachat",
    base: str = DEFAULT_BASE_COMMIT,
    repeats: int = 3,
    steps: int = 15,
    batch_size: int = 4,
    grad_accum: int = 1,
    arms: str = "all",
    points: str = "",
    timeout_s: float = 1800.0,
    remote_out_dir: str = "",
    out_dir: str = "/mnt/two/tmp/modal_exl3_results",
) -> None:
    bundle_bytes, resolved_base, resolved_head = build_git_bundle(base)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    print(
        f"[modal_bench] git bundle={len(bundle_bytes) / 2**20:.2f} MiB | "
        f"base={resolved_base[:12]} | head={resolved_head[:12]}",
        flush=True,
    )

    if action == "smoke":
        targets: list[tuple[str, Any]] = []
        gpu_norm = gpu.upper()
        if gpu_norm in ("BOTH", "BLACKWELL", "B200"):
            targets.append(("blackwell", smoke_blackwell_2gpu.spawn(bundle_bytes, resolved_base, resolved_head)))
        if gpu_norm in ("BOTH", "HOPPER", "H200"):
            targets.append(("hopper", smoke_hopper_2gpu.spawn(bundle_bytes, resolved_base, resolved_head)))
        if not targets:
            raise ValueError(f"Unsupported --gpu {gpu!r} for smoke; use 'both', 'B200', or 'H200'.")

        summary: dict[str, Any] = {}
        for label, call in targets:
            res = call.get()
            summary[label] = res
            (out_root / f"smoke_{label}.json").write_text(json.dumps(res, indent=2) + "\n")
            print(
                f"[modal_bench] Smoke {label} PASSED in {res['total_seconds']}s -> {out_root / f'smoke_{label}.json'}"
            )
        return

    if action == "track":
        gpu_arg = gpu.upper()
        if gpu_arg != "AUTO" and gpu_arg not in TRACK_RUNNERS:
            raise ValueError(f"Unsupported --gpu {gpu!r}; valid choices: ['AUTO', *{sorted(TRACK_RUNNERS)}]")
        preset_list = [item.strip() for item in presets.split(",") if item.strip()]
        spawned: list[tuple[str, str, Any]] = []
        for preset in preset_list:
            resolved_gpu = ("B300" if preset in B300_REQUIRED_PRESETS else "B200") if gpu_arg == "AUTO" else gpu_arg
            runner = TRACK_RUNNERS[resolved_gpu]
            spawned.append(
                (
                    preset,
                    resolved_gpu,
                    runner.spawn(
                        bundle_bytes,
                        resolved_base,
                        resolved_head,
                        preset,
                        baseline,
                        repeats,
                        steps,
                        points,
                        timeout_s,
                    ),
                )
            )
        plan_desc = [f"{p}@{g}" for p, g, _ in spawned]
        print(f"[modal_bench] Spawned {len(spawned)} parallel benchmark container(s): {plan_desc}", flush=True)
        for preset, resolved_gpu, call in spawned:
            report = call.get()
            dest = out_root / resolved_gpu.lower() / f"{preset}-{baseline}" / "result.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(report, indent=2) + "\n")
            print(
                f"[modal_bench] Completed {preset} on {resolved_gpu} ({report['wall_minutes']} min) -> {dest}",
                flush=True,
            )
        return

    if action == "sweep":
        gpu_arg = gpu.upper()
        preset_list = [item.strip() for item in presets.split(",") if item.strip()]
        spawned_sweeps: list[tuple[str, str, Any]] = []
        for preset in preset_list:
            resolved_gpu = (
                ("B300X2" if preset == "nemotron3_5-120b-sc" else "H200X2") if gpu_arg == "AUTO" else gpu_arg
            )
            if resolved_gpu not in SWEEP_RUNNERS:
                raise ValueError(f"Unsupported sweep --gpu {resolved_gpu!r}; valid choices: {sorted(SWEEP_RUNNERS)}")
            runner = SWEEP_RUNNERS[resolved_gpu]
            preset_bs = 1 if (preset == "nemotron3_5-120b-sc" and batch_size == 4 and grad_accum == 1) else batch_size
            preset_ga = 4 if (preset == "nemotron3_5-120b-sc" and batch_size == 4 and grad_accum == 1) else grad_accum
            spawned_sweeps.append(
                (
                    preset,
                    resolved_gpu,
                    runner.spawn(
                        bundle_bytes,
                        resolved_base,
                        resolved_head,
                        preset,
                        dataset,
                        steps,
                        preset_bs,
                        preset_ga,
                        arms,
                        remote_out_dir,
                    ),
                )
            )
        print(
            f"[modal_bench] Spawned {len(spawned_sweeps)} parallel sweep container(s): "
            f"{[f'{p}@{g}' for p, g, _ in spawned_sweeps]}",
            flush=True,
        )
        for preset, resolved_gpu, call in spawned_sweeps:
            summary = call.get()
            dest = out_root / "sweeps" / resolved_gpu.lower() / f"{preset}-{dataset}" / "summary.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(summary, indent=2) + "\n")
            print(
                f"[modal_bench] Completed sweep {preset} on {resolved_gpu} ({summary['wall_minutes']} min) -> {dest}",
                flush=True,
            )
        return

    raise ValueError(f"Unknown --action {action!r}; expected 'smoke', 'track', or 'sweep'.")
