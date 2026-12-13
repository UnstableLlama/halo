# EXL3 Quantized Base

An [ExLlamaV3](https://github.com/turboderp-org/exllamav3) EXL3 conversion loads as stored: every converted `nn.Linear`
becomes an `Exl3Linear` that keeps its weight at the conversion's bitrate (1–8 bits per weight, or 1.5 / 2.5 / 3.5)
and decodes it inside each matmul, and a MoE block's routed experts become an `Exl3Experts` of such linears. The base
is frozen; gradients flow through it to the input, so PEFT LoRA trains over it.

**Status: LoRA under plain data parallelism (`torchrun` or single-GPU `python`).** The Triton decode is bit-exact
against ExLlamaV3's kernels on real conversions (`scripts/profiling/exl3_parity.py`), and `scripts/training/sft.py`
trains LoRA over an EXL3 dense or MoE base on one GPU and across multiple ranks under `torchrun`
([Data parallelism](#data-parallelism)). Its adapter merges into the dense checkpoint the conversion was made from
([Merging](#merging)).

## Storage and decode

A converted linear stores, under the name its dense weight had:

| Tensor | Holds |
|---|---|
| `trellis` | int16 `[in / 16, out / 16, 16 × bitrate]`: one tail-biting bit ring per 16×16 tile |
| `suh`, `svh` | fp16 per-channel scales on the input and output side (`su`, `sv`: packed signs of an early conversion) |
| `mcg`, `mul1` | a marker naming the codebook; neither means 3INST |
| `bias` | the layer's bias, when it has one (`out_features` or converter-padded to `padded_out_features`) |

The effective `[in, out]` weight is `diag(suh) · H · decode(trellis) · H · diag(svh)`, with `H` the orthonormal
Sylvester-Hadamard matrix block-diagonal at 128 and each side padded up to a multiple of 128.

`decode_trellis` (`halo/kernels/exl3/trellis.py`): each weight reads a 16-bit window of its tile's ring, the window
is a state whose fp16 value the codebook defines by a short hash, and the 256 values of a tile land in tensor-core
order. A CUDA trellis decodes in one Triton launch that computes each value, any other device in plain PyTorch off a
65,536-entry table of them, to the same bits; neither needs a compiled extension. The kernel has four variants, one
per value formula (`mul1`; `3inst` and `mcg` share one) and 16-bit float type, each for every bitrate and layer size,
all compiled at load by the warm-up the quantizer registers (`warm_exl3_kernels`).

`Exl3Linear` (`halo/kernels/exl3/linear.py`) rotates the activations instead of the weight:
`y = H(H(x · suh) @ decode(trellis)) · svh`. On CUDA, pad/unpad, per-channel scaling (`suh` / `svh`) and the 128-wide
Walsh-Hadamard transform run in a single fused Triton kernel (`rotate_blocks_with_scale`) whose backward is the
symmetric launch saving only the compact scale buffer. Both `Exl3Linear` and `Exl3LinearBank` cache their decoded
weight for backward inside `BackwardWeightHold` (`BACKWARD_WEIGHT_BYTES`: 512 MiB on <=32 GiB GPUs / CPU,
`LARGE_VRAM_BACKWARD_WEIGHT_BYTES`: 4 GiB on >=48 GiB GPUs such as H100, H200, B200, B300 and RTX PRO 6000); past
the budget the backward decodes again. `.weight` decodes the dense `[out, in]` weight on every read and is not a
parameter.

## Loading

Importing `halo.model_loading.exl3_quantizer` registers `quant_method: "exl3"` with transformers, the entry a
conversion writes into `config.json`, and `halo/model_loading/quantization_routes.py` accepts `"exl3"` as a declared
quantization route. `Exl3Quantizer` scans headers across all shards (handling modules split across shard boundaries),
maps each trellis to its `nn.Linear` through the family's key renames (`build_key_plan`), swaps the module, and lets
the weight loader fill its buffers. The fp16 scales keep their precision across `.to(torch.bfloat16)` casts. A
converted `lm_head` drops its tie to the embedding, and `_retie_shared_weights` skips decoding it.

### MoE expert banks

Transformers holds a MoE block's routed experts as one container of stacked 3-D parameters (`gate_up_proj [E, 2M, H]`
and `down_proj [E, H, M]` for standard GLU, `[E, H, 2M]` / `[E, M, H]` with `gate_up_proj_bias` / `down_proj_bias` for
GPT-OSS clamped SwiGLU, or `up_proj [E, M, D_in]` and `down_proj [E, D_in, M]` for gateless MLP banks such as
Nemotron-H), while a conversion stores one linear per expert and projection (`<container>.<e>.gate_proj.trellis`,
`up_proj`, `down_proj`; `w1` / `w3` / `w2`; or `up_proj` / `down_proj` for gateless MLPs). The quantizer groups those
keys by container and replaces supported stacked containers with an `Exl3Experts` (`halo/kernels/exl3/experts.py`):
one `Exl3Linear` per expert and projection, registered as `<e>.<projection>` so the weight loader fills them from the
checkpoint's own keys. Unsupported custom-gate or softcapped containers (such as Inkling 2) are refused loudly.
When a composite EXL3 checkpoint is loaded into a text-only class (`text_only_model: true`), root `quantization_config`
carries onto the text sub-config and trellises under absent sibling vision/audio/MTP towers are skipped cleanly.

`Exl3Experts` keeps the container's `forward(hidden_states, top_k_index, top_k_weights)` contract, including the
`num_experts` index that routes a slot nowhere, and its `num_experts`, `hidden_dim`, `intermediate_dim` and `act_fn`. It
has no parameters: `gate_up_proj` and `down_proj` do not exist on it.

After the weights load, `stack_experts` folds a bank's per-expert linears into one `Exl3LinearBank` per projection,
registered under the projection's name, its trellises and scale vectors stacked on a leading expert axis. The stacked
forward counts and sorts routed rows on GPU without host synchronizations (using fixed-shape `scatter_add_` and a
stable `argsort`), and each projection costs one decode of the whole bank, two fused per-expert scaled rotations and
one grouped matmul (`torch.nn.functional.grouped_mm` in bf16 on CUDA, per-expert fallback elsewhere). `warm_exl3_kernels`
warms both small-tile and large-tile CUTLASS grouped GEMMs alongside the decode and fused rotation kernels. A bank
whose experts differ in shape, bitrate or codebook within a projection stays one linear per expert.

### LoRA on a stacked bank

`build_peft_config` registers `Exl3LinearBankLora` (`halo/model_loading/exl3_expert_lora.py`) as PEFT's tuner layer
for an `Exl3LinearBank` whenever the model holds one, and `split_expert_lora_targets` leaves expert projections in
`lora_target_modules` for EXL3 checkpoints so standard list-form configs reach attention, dense MLPs and every stacked
bank directly:

```yaml
use_grouped_gemm: false
lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
```

The layer holds one pair of factors for all experts, `lora_A.<adapter>.weight [E, in, r]` and
`lora_B.<adapter>.weight [E, r, out]` at the projection's own width, and adds `scaling * dropout(x) @ A @ B` through
two grouped matmuls in bf16 on CUDA even while PEFT keeps the master parameters in fp32. The rank and bank widths must
be multiples of 8 (the grouped GEMM's 16-byte bf16 stride alignment). DoRA, a LoRA bias and a non-default init raise.

The adapter saves and restores as any PEFT adapter does. Its keys end in `.lora_A.weight` / `.lora_B.weight`, which
keeps them apart from the native expert-adapter keys of the EP layers (`is_expert_lora_key`).

A bank loads quantized whole or not at all. The load raises when a container's experts are not all present, when one
lacks a projection, or when the projections mix the two namings. A trellis that matches neither an `nn.Linear` nor an
expert of a stacked container raises too.

## Merging

A trellis holds no delta, so an adapter trained over an EXL3 base folds into the dense checkpoint the conversion was
made from, which the adapter does not record: name it with `--base_model`. That selects the
[streaming merge](peft.md#streaming-merge), and the merged checkpoint has the dense model's keys, shapes and dtypes.

```bash
python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir checkpoints/exl3-lora --output_dir checkpoints/exl3-merged \
    --base_model google/gemma-4-26B-A4B-it
```

Linear adapters fold as over any base. A bank adapter's stacked factors are an expert layer's deltas in the matmul
convention, `scaling * bmm(A, B)` per projection (normalizing both `gate_proj`/`up_proj`/`down_proj` and
`w1`/`w3`/`w2`), and fold through the family's `ExpertLayout` as native expert LoRA does, with each projection's
scaling read from the PEFT config. A bank adapter trained under `text_only_model: true` over a composite EXL3
checkpoint folds into the composite dense base's language-model keys. Without `--base_model` the merge raises before
loading the EXL3 base, streaming or in memory.

## Data parallelism

Every rank holds a whole quantized base, so plain data parallelism (under `torchrun` or plain `accelerate launch`)
and Ulysses Context Parallelism (`context_parallel_size > 1` on non-hybrid models) skip FSDP2 and DDP wrapping and
take the gradient sync a bitsandbytes QLoRA base takes ([Data Parallelism](../parallelism/data-parallelism.md)): each
rank keeps every adapter whole, every floating-point parameter starts from rank 0's copy, and the trainer averages the
trainable gradients once a step. The FSDP shaping knobs raise as they do under QLoRA. The trellises and scales are
buffers, so `has_packed_quantized_params` is false for an EXL3 base and `has_exl3_layers` selects the route;
Accelerate FSDP, rollout-engine weight sync, and adapter sync refuse EXL3 explicitly.

`tests/gpu/trainers/lora/test_exl3_bank_lora_grad_sync.py` holds one step's averaged gradient on two ranks to a
reference from a second copy of the model, verifies one gradient sweep per step with no FSDP2/DDP wrap and identical
parameters across ranks, and restores a saved adapter through `restore_adapters`.

## Halo's load path

`halo/model_loading/model_preparation.py` imports the quantizer, so every Halo load resolves `quant_method: "exl3"`.
The checkpoint's own `config.json` selects it: the run sets no `load_in_4bit` and passes no quantization config.
`examples/sft/gemma4/gemma4-26b-a4b-ultrachat-exl3-lora.yaml` is the recipe: LoRA on attention, the dense MLP and
every routed expert of Gemma-4 26B-A4B.

| Seam | Behavior over an EXL3 checkpoint |
|---|---|
| `reject_undecodable_quantization` (`quantization_routes.py`) | Accepts `quant_method: "exl3"` alongside `"bitsandbytes"` |
| `reject_unsupported_exl3_load` (`load_rules.py`) | Raises under EP / TP / ETP / PP, grouped-GEMM MoE loaders, Accelerate FSDP, bitsandbytes config, `init_from_scratch` or low-precision compute |
| `load_distributed_model`, plain data parallelism | The whole-model `from_pretrained` keeps every `Exl3Linear` and `Exl3Experts`; dense parameters load at the run dtype |
| `sanitize_liger_config` (`liger/dispatch.py`) | Forces `fused_linear_cross_entropy: false` so Liger never reads `lm_head.weight` every step |
| `configure_adapter_training` | Raises when no adapter would be created: the quantized linears hold no parameter, so a full fine-tune would train only embeddings and norms |
| `build_peft_model` | Skips peft's `prepare_model_for_kbit_training`, which upcasts every half-precision parameter to fp32; `get_peft_model` freezes the base. Adapters take peft's default dtype, fp32, as over a dense bf16 base |

## Limitations

- Plain data parallelism (`torchrun` or plain `accelerate launch`), single-GPU `python`, and Ulysses Context
  Parallelism (`context_parallel_size > 1` on non-hybrid models) are supported. EP, TP, ETP, PP, Accelerate FSDP,
  hybrid CP, and rollout-engine weight/adapter sync refuse EXL3 checkpoints.
- Unsupported custom-gate or softcapped stacked expert containers (such as `inkling2_loop`, which also quantizes its
  embedding table) are refused; plain-GLU MoEs (Gemma 4, Qwen3-MoE, Qwen3.5/3.6, Mistral 4), GPT-OSS clamped SwiGLU
  with per-expert biases (`gpt_oss`), and gateless ReLU² MLP banks (`nemotron_h`, via `text_only_model: true` on the VL
  composite) are supported.
- A stacked bank decodes all of its experts every pass, whether or not a batch routes to them, and holds one
  projection's dense bank (`[E, in, out]` at the run dtype) while it multiplies.
- A bank adapter saves stacked factors, not the one-pair-per-expert keys a PEFT adapter trained on per-expert
  linears has. `merge_and_unload` refuses it; [Merging](#merging) folds it onto the dense base.
- The merge cannot check that `--base_model` is the checkpoint a conversion was made from: any dense checkpoint with
  the same keys and shapes is accepted.
- Off CUDA, the PyTorch decode builds int64 temporaries of about 32 bytes per weight per pass
  (`DECODE_CHUNK_WEIGHTS` bounds a pass).
