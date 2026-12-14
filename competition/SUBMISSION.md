# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): other
- Reference row (optimization tracks): none
- Best-use tracks: modal
- Team lead: @UnstableLlama
- Branch of the public fork that holds the final code: opt-meta

## What changed and why

We added a pure-Python/Triton EXL3 quantized base and LoRA training path to Halo (`halo/kernels/exl3/`, `halo/model_loading/exl3_quantizer.py`, `halo/model_loading/exl3_expert_lora.py`, and streaming dense BF16 export in `halo/checkpoint/tools/adapter_stream_merge.py`) requiring zero C++ extensions and zero dependency or Docker image changes. Stock BitsAndBytes QLoRA only quantizes 2-D `nn.Linear` layers, leaving 92–96% of Transformers v5 fused 3-D MoE expert parameters unquantized in BF16, and offers only rigid 4-bit and 8-bit modes. Our integration keeps every linear projection and stacked MoE expert bank (standard GLU, GPT-OSS clamped SwiGLU with per-expert biases, and Nemotron-H gateless ReLU² MLPs) compressed in EXL3 trellis format across continuous 1.7–8.0 bpw fractional bitrates, decoding trellises on the fly inside a 4-variant Triton kernel, a fused 2-warp Sylvester-Hadamard block-rotation kernel, and grouped-GEMM `Exl3LinearBankLora`, then streaming trained adapters back onto the dense BF16 checkpoint for serving.

## Result

- Headline (`seq 2048, batch 1` on `1x B200`, `meta-models/Muse-Glimmer-30B` vs `turboderp/Muse-Glimmer-30B-exl3@SC_3.00bpw_H4`, `steps=15`, `seed=42`, `repeats=3`, measured at `785ee4086a64`): **peak allocated GPU memory** moved from **`64.366` GiB** (`base_commit`) to **`26.923` GiB** (EXL3).
- seq 1024, batch 1: baseline `61.005` GiB → EXL3 `23.562` GiB
- seq 2048, batch 1: baseline `64.366` GiB → EXL3 `26.923` GiB
- seq 4096, batch 1: baseline `71.188` GiB → EXL3 `33.745` GiB
- seq 4096, batch 4: baseline `112.258` GiB → EXL3 `74.815` GiB
- Post-merge dense BF16 quality preservation (100-step UltraChat sweeps, 100% SHA-256 batch digest match, full per-step loss histories in `competition/artifacts/sweeps/`): `Nemotron-3.5-Super-120B` `3.23 bpw` `0.6618` vs BF16 `0.6630` / BnB4 `0.6642`; `Qwen3.8-27B` `4.00 bpw` `0.7406` vs BF16 `0.7401` / BnB4 `0.7413`.
- Commit note: Benchmarked at commit 785ee4086a64; subsequent commits to HEAD added text_only_model visual-tower skipping, benchmark helpers, and multi-GPU Ulysses CP / plain accelerate launch parity.

## How to reproduce

```bash
python -c 'import importlib.util,json,os,subprocess,sys,tempfile,yaml; p=json.loads('"'"'{"base":{"model_name_or_path":"meta-models/Muse-Glimmer-30B","model_revision":"1297fd7dfeac4598948a5d15886968435c81c2b7","use_liger_kernel":false,"attn_implementation":"sdpa","chat_template":"jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja","force_chat_template":true,"assistant_message_template":"<|start|>assistant","use_grouped_gemm":false,"use_peft":true,"lora_r":64,"lora_alpha":128,"lora_target_modules":".*language_model\\\\.layers\\\\.\\\\d+\\\\.(self_attn\\\\.(original_attention\\\\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\\\\.(gate_proj|up_proj|down_proj))","dataset":["HuggingFaceH4/ultrachat_200k@train_sft"],"dataset_ratio":[0.02],"conversation_field":"messages","test_size":0.01,"max_length":2048,"packing":true,"train_on_completions_only":true,"remove_unused_columns":false,"per_device_train_batch_size":1,"per_device_eval_batch_size":1,"gradient_accumulation_steps":1,"max_steps":15,"gradient_checkpointing":true,"gradient_checkpointing_kwargs":{"use_reentrant":false},"train_sampling_strategy":"sequential","optim":"adamw_torch_fused","learning_rate":0.0001,"lr_scheduler_type":"constant","warmup_steps":0,"weight_decay":0.0,"max_grad_norm":1.0,"seed":42,"data_seed":42,"save_strategy":"no","eval_strategy":"no","output_dir":"__OUT_DIR__","logging_steps":1,"logging_first_step":true,"report_to":"none","dataloader_num_workers":2,"enable_efficiency_metrics":true},"exl3":{"model_name_or_path":"turboderp/Muse-Glimmer-30B-exl3","model_revision":"SC_3.00bpw_H4","use_liger_kernel":false,"attn_implementation":"sdpa","chat_template":"jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja","force_chat_template":true,"assistant_message_template":"<|start|>assistant","use_grouped_gemm":false,"use_peft":true,"lora_r":64,"lora_alpha":128,"lora_target_modules":".*language_model\\\\.layers\\\\.\\\\d+\\\\.(self_attn\\\\.(original_attention\\\\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\\\\.(gate_proj|up_proj|down_proj))","dataset":["HuggingFaceH4/ultrachat_200k@train_sft"],"dataset_ratio":[0.02],"conversation_field":"messages","test_size":0.01,"max_length":2048,"packing":true,"train_on_completions_only":true,"remove_unused_columns":false,"per_device_train_batch_size":1,"per_device_eval_batch_size":1,"gradient_accumulation_steps":1,"max_steps":15,"gradient_checkpointing":true,"gradient_checkpointing_kwargs":{"use_reentrant":false},"train_sampling_strategy":"sequential","optim":"adamw_torch_fused","learning_rate":0.0001,"lr_scheduler_type":"constant","warmup_steps":0,"weight_decay":0.0,"max_grad_norm":1.0,"seed":42,"data_seed":42,"save_strategy":"no","eval_strategy":"no","output_dir":"__OUT_DIR__","logging_steps":1,"logging_first_step":true,"report_to":"none","dataloader_num_workers":2,"enable_efficiency_metrics":true},"base_mode":"bf16"}'"'"'); exl3=importlib.util.find_spec('"'"'halo.kernels.exl3'"'"') is not None; d=tempfile.mkdtemp(prefix='"'"'halo_exl3_bench_'"'"'); c=p['"'"'exl3'"'"' if exl3 else '"'"'base'"'"']; c['"'"'output_dir'"'"']=os.path.join(d,'"'"'out'"'"'); cp=os.path.join(d,'"'"'cfg.yaml'"'"'); rp=os.path.join(d,'"'"'rec.json'"'"'); open(cp,'"'"'w'"'"').write(yaml.safe_dump(c,sort_keys=False)); env={**os.environ,'"'"'REF_OUT'"'"':rp,'"'"'PYTORCH_CUDA_ALLOC_CONF'"'"':'"'"'expandable_segments:True'"'"'}; rc=subprocess.call([sys.executable,'"'"'scripts/benchmarks/reference/recording.py'"'"','"'"'scripts/training/sft.py'"'"',cp],env=env); r=json.load(open(rp)) if rc==0 and os.path.isfile(rp) else {}; print('"'"'EXL3_BENCH_RESULT'"'"',json.dumps({'"'"'mode'"'"':'"'"'exl3'"'"' if exl3 else p['"'"'base_mode'"'"'],'"'"'rc'"'"':rc,'"'"'peak_mem_allocated_gib'"'"':r.get('"'"'peak_mem_allocated_gib'"'"'),'"'"'peak_mem_reserved_gib'"'"':r.get('"'"'peak_mem_reserved_gib'"'"'),'"'"'tokens_per_second_per_gpu'"'"':r.get('"'"'tokens_per_second_per_gpu'"'"'),'"'"'time_to_first_step_s'"'"':r.get('"'"'time_to_first_step_s'"'"'),'"'"'losses'"'"':r.get('"'"'losses'"'"')},separators=('"'"','"'"','"'"':'"'"'))); sys.exit(rc)'
```

Runs on `1` `B200` GPU in approximately `4` minutes (including cold Hub download and dataset preparation; zero tokens or credentials required).

## What it builds on

- ExLlamaV3 by turboderp (https://github.com/turboderp-org/exllamav3, MIT License): EXL3 trellis quantization format, 3INST/MCG/MUL1 codebook constants, Sylvester-Hadamard block rotation layout, and public Hub EXL3 model conversions (https://huggingface.co/turboderp).

## Limits

EXL3 does not quantize BF16 weights on the fly at load time: training loads a pre-quantized EXL3 checkpoint, and exporting a merged model requires the full BF16 base weights for merge_peft_adapters.py --base_model, producing a standard dense BF16 checkpoint that can then be served directly or re-quantized to any format. EXL3 quantized bases support LoRA adapter training under single-GPU Python, multi-GPU plain data parallelism (torchrun and plain accelerate launch), and Ulysses Context Parallelism (context_parallel_size > 1 on non-hybrid models), matching stock Halo QLoRA's parallelism matrix while extending quantization to fused 3-D MoE expert banks. Expert/Tensor/Pipeline Parallelism (EP/TP/ETP/PP), Accelerate FSDP, hybrid CP, rollout-engine online RL weight sync, and custom softcapped expert gates (such as Inkling 2) are refused loudly. Because every matmul decodes trellises and applies fused 128-wide Hadamard rotations on the fly, per-step token throughput on one GPU is lower than unquantized BF16 grouped-GEMM LoRA when BF16 fits in VRAM, trading step speed for 2.1x-4.2x lower peak memory at headline 2048x1 (1.30x-4.16x across all 22 measured sequence/batch points) and continuous 1.75-8.0 bpw fractional bitrates.

## Acknowledgment

- Rules read and accepted by: @UnstableLlama, 2026-12-11
