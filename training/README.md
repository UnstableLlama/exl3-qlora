# EXL3 QLoRA training scripts

User-facing entry points for the QLoRA-on-EXL3 training path. The importable
library code behind them lives in the `exllamav3.training` package
(`exllamav3/training/`); this directory holds the runnable scripts, in the same
way `examples/` holds upstream's inference examples. `examples/` itself is kept
byte-identical to upstream — everything fork-specific lives here.

Quick start (full version in the repo [README](../README.md)):

```bash
# 1. prove the differentiable forward is correct for YOUR model (run this first)
python training/qlora_validate_native.py --model /path/to/exl3-model --compute-dtype bfloat16

# 2. edit the config, then train
python training/qlora_train.py --config training/qlora_train_config.yaml

# 3. before/after comparison on the native inference path
python training/qlora_infer_native.py --model /path/to/exl3-model --adapter out/my_adapter
```

## Files

- `qlora_train.py` + `qlora_train_config.yaml` — the YAML launcher (single
  command entry point) and its fully-commented reference config. `method:`
  picks the objective — `sft` (next-token CE, default), `ebft`, or a preference
  objective `dpo` / `kto` / `simpo` / `orpo`, or `grpo` — and `parallel:` picks the single-GPU,
  layer-split, or DDP backend (`ebft` and the preference methods are
  single/split only). A paired SFT-vs-EBFT A/B is the same config with only
  `method` (and `out`/`run_name`) changed; see `semancer_llama1b_{sft,ebft}.yaml`
  in the repo root for a worked pair. The preference methods need a
  preference-shaped dataset, so they get their own ready-to-run template,
  `qlora_train_pref_config.yaml` (switch `method` between `dpo`/`kto`/`simpo`/`orpo`);
  GRPO has `qlora_train_grpo_config.yaml`.
- `qlora_train_native.py` — the single-GPU / layer-split SFT trainer (plain
  PyTorch, no transformers). Also home to the shared data/tokenization helpers
  the other trainers import.
- `chat_turns.py` — multi-turn chat rendering with exact loss-mask
  segmentation, shared by the SFT and preference trainers. OpenAI-style
  `messages` conversations (SFT `--messages-key`, DPO/KTO conversational
  prompt columns) render turn-by-turn with ONLY assistant turns supervised —
  user/system/tool turns and assistant headers are masked to -100 by default,
  with exact boundaries because each segment is tokenized separately (no
  Unsloth-style template-marker search). Multi-turn data needs an explicit
  `--prompt-format` (`auto`'s per-arch default prompt is single-turn only —
  such rows fail fast instead of being silently truncated, which is what the
  old `extract_single_turn` path did). CPU-tested in
  `tests/test_chat_turns.py`.
- `vision_data.py` — `--vision`: image+text rows. Flattens content-parts
  messages (Axolotl/OpenAI layout: `{type: image, path|url|base64|image}`,
  or bare image parts drawn from the row's `--images-key` column) into
  sentinel-carrying strings so every renderer above works unchanged, then
  splices the architecture's own image token layout in at the sentinels and
  attaches the per-image bookkeeping (feature keys, 3-D mRoPE positions) the
  differentiable forward needs. The frozen vision tower and the splice math
  live in `exllamav3/training/vision.py`. CPU-tested in
  `tests/test_vision_training.py`; the box gate is
  `qlora_validate_native.py --image`.
- `chat_jinja.py` — `--prompt-format jinja`: the same segment contract, but
  rendered through the model directory's own Jinja chat template
  (`chat_template.jinja` / `chat_template.json` / `tokenizer_config.json`;
  `--chat-template-file` overrides). Segments come from incremental prefix
  rendering (`messages[:i]` diffs, always `add_generation_prompt=False` for
  the conversation itself), with the assistant header/prefill split off via
  the template's own `add_generation_prompt=True` rendering — so everything
  the model would generate (reasoning span, content, tool-call block, turn
  close) is supervised and everything it would be prompted with is masked.
  This unlocks what the hardcoded formats reject: `tool` roles,
  `tool_calls` + `reasoning_content` message keys, a per-row `tools` column,
  and template variables — `--template-vars '{"enable_thinking": false}'`
  globally, plus per-row `template_vars` / `chat_template_kwargs` columns
  (synonyms; the tabby and llama-server names for the same bag). So a
  dataset row can be `{messages, tools, template_vars}`. An assistant turn
  with `tool_calls` is supervised through its turn-close token, which is
  exactly what triggers the tool-call finish reason at inference — the
  template takes care of it. Caveats: the template must be prefix-monotonic
  (templates that strip `reasoning_content` from history render fine as long
  as reasoning appears only on the final assistant turn — the shape
  OAI-style APIs return; rows that violate this are skipped and counted).
  Multimodal content-parts lists pass through the template (placeholders and
  all) but training is text-only — no pixel features are attached; such rows
  are counted and reported. CPU-tested in `tests/test_chat_jinja.py`.
- `qlora_train_native_ddp.py` — the multi-GPU DDP variant (run under
  `torchrun`).
- `qlora_train_pref.py` — DPO / KTO / SimPO / ORPO preference training on the
  native path. DPO/KTO use the adapter-disabled base as the frozen reference
  (no second model copy); SimPO (`--method simpo`) is reference-free —
  length-normalized rewards with a target margin `--gamma`, no reference
  forward at all (roughly half the compute of a DPO step), optional
  `--sft-weight` NLL mix (CPO-SimPO); ORPO (`--method orpo`) is reference-free
  too — SFT NLL on the chosen rows plus an odds-ratio preference term at
  `--beta` (the paper's λ, default 0.1), `--orpo-nll full|completion` choosing
  whether the NLL spans the prompt (TRL/axolotl parity) or only the answer.
- `qlora_train_grpo.py` — GRPO (arXiv:2402.03300; TRL `GRPOTrainer` semantics):
  on-policy RL from plug-in reward functions. Per step: G completions per
  prompt through the native generator with the adapter in the runtime LoRA
  slots (`--rollout-sampler exact` for the differentiable forward instead),
  `--reward` functions in TRL's signature (built-ins or `file.py:func`),
  group-relative advantages, the clipped surrogate with `--loss-type
  dapo|grpo|bnpo|dr_grpo`, optional `--beta` k3 KL against the adapter-disabled
  base. `--self-test` prints one generation batch with rewards and exits.
- `qlora_train_ebft.py` — Energy-Based Fine-Tuning (EBFT, arXiv:2603.12248):
  on-policy feature-matching policy gradient. The frozen feature network is
  the adapter-disabled base (the DPO/KTO reference trick); rollouts use the
  exact sampler over the differentiable forward; rewards/RLOO live in
  `exllamav3/training/ebft.py` (reference-faithful to `sjelassi/ebft_openrlhf`,
  CPU-tested in `tests/test_ebft.py`). Run `--self-test` first on a new
  model. First known EBFT + LoRA/quantized implementation — treat results
  as research, compare against an SFT baseline on the same data.
- `run_report.py` — the default local logging path (replaces wandb for
  shareable dashboards). Every run with an `--out` streams config + per-step
  metrics + evals to `<out>/run_report/` and renders a self-contained
  `report.html` (inline vanilla-JS SVG charts, no CDN, no account) on finish;
  a crash still renders whatever it logged. Used by both the SFT
  (`qlora_train_native.py`) and EBFT trainers with a shared metric schema, so
  SFT-vs-EBFT runs render comparable dashboards. `--no-report` opts out;
  `--wandb-project` is still available but off by default. CPU-tested in
  `tests/test_run_report.py`.
  `--live-report` (SFT, EBFT, and DDP trainers) additionally serves a LIVE
  monitor from a localhost http thread and opens it in the browser at run
  start: the same report page redraws its charts as metrics stream in, plus a
  step viewer that decodes the exact examples any optimizer step trains on --
  browsable backward AND forward, since the data order is deterministic and
  batches are recomputed on demand from the trainer's memory (under DDP, every
  rank's shard, labeled by rank). Nothing about the dataset is written to disk
  or into `report.html`: the shareable artifact stays dataset-free, and the
  live view dies with the trainer process.
- `lora_capacity.py` — dataset size vs. adapter capacity, in bits (after
  Engram's "Predicting LoRA size for any dataset"). With `--dataset-bits N`
  (off by default; e.g. `256` examples, `-1` = all) the SFT trainer
  (`qlora_train_native.py`, single/split) sizes the training set under the
  frozen base model before step 1, prints the adapter's estimated capacity
  and the rank range that would fit the set, and logs `capacity/stored_kb`,
  `capacity/stored_frac` and `capacity/bits_per_param` each step. The report
  fits a log-logistic curve to the stored bits and says whether the run is
  capacity-bound (raise the rank) or step-bound (train longer). The capacity
  is a range: per-matrix theory up to a x2.5 joint-training bonus that the
  post measured on one 0.8B full-precision model, uncalibrated for EXL3
  bases. "Fits" means memorizing the training set, not generalizing; in the
  first epoch the stored figure reflects loss on unseen examples. CPU-tested
  in `tests/test_lora_capacity.py`.
- `realtime_chat.py` — interactive demo of REAL-TIME (inference-time)
  training: one loaded model chats through the normal generator AND trains
  its LoRA adapter in place (`exllamav3.training.RealtimeQLoRA`). `/learn
  <corrected reply>` retrains the last exchange (SFT), `/prefer <better
  reply>` trains one DPO pair (the model's own reply rejected, yours chosen,
  the history as the prompt), `/good` / `/bad` label the last reply for KTO,
  `/ingest file.jsonl` feeds a batch of samples, `/lr` sets the constant
  learning rate live, `/unload` compares against the base model. Ingest
  accepts SFT rows and TRL explicit-prompt preference rows in one call —
  `{"prompt", "chosen", "rejected"}` (DPO) and `{"prompt", "completion",
  "label"}` (KTO), prompt as a message list rendered through the chat
  template or a rendered string — with the same losses and knobs as
  `qlora_train_pref.py` (`beta`, `dpo_loss` sigmoid/hinge/ipo,
  `label_smoothing`, `kto_loss` kto/apo_zero_unpaired, desirable/undesirable
  weights; the frozen base is the reference model via the adapters-disabled
  forward, no second copy). Consecutive same-kind samples form the
  micro-batches and a kind change closes the accumulation window; KTO's KL
  reference point needs `batch_size >= 2`, a singleton row trains with KL =
  0 (the `apo_zero_unpaired` loss). The coordinator alternates serving and
  training under a readers/writer lock, pushes updated adapter weights into
  the runtime LoRA slots in memory after every ingest (no save/load
  round-trip), nukes the generator's page table on each update (cached KV is
  stale after a weight change; target only `q/o/gate/up/down_proj` for an
  adapter-free KV cache instead), and writes timestamped rollback
  checkpoints (ordinary PEFT dirs — they load everywhere the offline
  trainers' adapters do). Between ingests the persistent training state
  (fp32 LoRA masters, Adam moments, PiSSA offsets) is parked in system RAM
  and the CUDA cache flushed, so an idle-but-trainable server holds only its
  serving footprint in VRAM; the next ingest moves it back, value-exact both
  ways (`offload_when_idle`, on by default; `--no-idle-offload` to keep it
  resident). The mirror image covers serving-only component models: a vision
  tower or MTP/draft head loaded next to the text trunk is never trained (the
  LoRA targets live in the trunk), so `rt.attach_aux_models(vision_model,
  draft_model)` parks them OUT of VRAM for the duration of every ingest and
  restores them — same devices, value-exact, guaranteed even if the ingest
  fails — before serving resumes (`offload_aux_when_training`, on by default;
  `exllamav3.training.ModelParker` is the reusable mechanism). The LM-head
  loss runs in vocab-column tiles (`head_vocab_chunk`, default 32768;
  `--head-vocab-chunk 0` for the single-shot head): the one-shot fused head
  reconstructs the full `[hidden, vocab]` weight plus two fp32 copies of it,
  ~12 GB on a 248k-vocab 27B (Qwen3.5), on a card that is also holding the
  served model, its KV cache and a draft model — that surfaced as CUDA
  driver errors (`device not ready`, an allocator INTERNAL ASSERT) under
  expandable segments rather than a clean OOM. Each vocabulary tile retains
  one fp16 `[hidden, 32768]` slice; EXL3 reconstruction uses internal tiles of
  at most 2048 columns to bound the additional fp32 Hadamard workspace.
  The previous weight tile is released before reconstructing the next one.
  Reduce `head_vocab_chunk` further if the serving GPU has little free VRAM.
  The demo's
  `--mtp` flag loads the model's MTP head for speculative decoding and wires
  exactly this. The offline trainer loads a component only when asked to
  (`--vision` for the tower, `--mtp-targets` to *train* the head — see the
  MTP section below); otherwise only `Model.from_config(config)`'s text trunk
  — so this applies to the serve-and-train path only. The script doubles as the reference wiring
  for server backends (e.g. tabbyAPI's `backends/exllamav3/model.py`); the
  `[integration]`-marked lines are the complete glue. CPU-tested in
  `tests/test_realtime.py`.
  **Head-only training, and the inference CPU expert offload.** With an empty
  `--targets` nothing in the trunk trains and it becomes a frozen feature
  extractor (no checkpointing, no backward through the blocks) for whichever
  head does: `--lora-head` (`RealtimeConfig.lora_head`) puts a low-rank
  adapter on the LM output head, pushed into the head's runtime LoRA slot
  after every ingest so generation follows; `--mtp --mtp-targets [LEAF ...]`
  (`train_mtp` + `RealtimeQLoRA(..., mtp_model=draft_model)`) adapts the MTP
  draft head the generator speculates with, which then stays in VRAM during
  ingests instead of being parked. Both can be on at once, and either can
  ride next to ordinary trunk targets. `--serving-trunk` (`serving_trunk`,
  head-only runs only) goes one step further and takes the trunk's final-norm
  state from the *inference* forward (`backbone.serving_final_state`, the
  export hook the generator's MTP draft wiring already reads) instead of the
  differentiable one. That is the only trunk forward that runs on a model
  loaded with `EXL3_MOE_CPU_OFFLOAD` / `EXL3_MOE_CPU_SPLIT` -- the offloaded
  experts are neither differentiable nor on the GPU, and a head-only run
  needs neither -- so this is how realtime training works on a CPU-offloaded
  MoE:
  ```
  EXL3_MOE_CPU_SPLIT=96 python training/realtime_chat.py --model M \
      --targets --lora-head --serving-trunk
  ```
  Limits: SFT samples only while a head trains (the preference objectives
  score through the frozen head), text only and unpacked under
  `--serving-trunk`, no decoder without a final RMSNorm there
  (Qwen3.8-Flash-Next's stream-stack mixer), and the trained MTP head itself
  must be GPU-resident. A fully trained head (`train_head`) has no runtime
  form and is not offered on the realtime path. CPU-tested in
  `tests/test_serving_trunk.py`: loss and head gradients through the serving
  route equal the native route's on the same batch (exactly with an fp32
  state, to rounding with the hook's fp16 one), against a plain-torch
  stand-in for `Model.forward`. **Not yet box-validated** -- the real
  inference forward needs the compiled extension; the on-box gate is a
  same-batch loss comparison of `serving_trunk` on/off on a resident load,
  then one ingest on a CPU-offloaded one. Head-only runs also skip main
  trunk KV-cache invalidation on adapter updates (so with
  `--no-cache-offload` / `offload_cache_when_training=False`, prefix-cached
  pages survive ingests untouched).
  **Continual MTP adaptation & idle EXL3 baking (`ContinualMTP`, `bake_mtp`).**
  An MTP draft head can continuously adapt to live serving traffic with zero
  output-quality risk (speculative decoding verifies every drafted token) and
  periodically bake its adapter back into EXL3 weights so inference runs
  pure native kernels with zero runtime LoRA overhead:
  - *Drop-in generator capture (`exllamav3.training.ContinualMTP`):*
    `cmtp.attach_generator(generator)` installs a lightweight observer on
    `Generator` (no-op when unset, zero host-side state plumbing) that taps
    each completed generation's tokens, assistant-only mask, cached
    `trunk_hidden` (`export_states`, skipping the trunk completely during
    idle training), optional top-K target logits (`capture_topk` for
    streaming full-vocab-normalized KL distillation via
    `fused_linear_topk_kl` / `fused_linear_topk_kl_vocab_chunked`), and
    per-job draft acceptance stats. Long (50k+) agentic sessions are
    automatically tail-cropped to `max_window_tokens` while keeping full-50k
    trunk representations inside `trunk_hidden`; turns sit in a byte-bounded
    host-RAM ring buffer with rejection-weighted replay.
  - *ReLoRA-style idle baking (`rt.bake_mtp()` / `exllamav3.training.mtp_bake`):*
    Merges adapted MTP LoRA deltas into clean fp32 host-RAM masters (never
    re-quantizing a previously baked quant, eliminating generational drift;
    persisted as `mtp_master.safetensors`), quantizes them with EXL3's
    calibration-free trellis encoder (`quantize_exl3`), writes an atomic
    standalone `mtp.safetensors` overlay, hot-swaps `draft_model` in VRAM
    (rebuilding all C++ `BC_*` handles), resets MTP LoRA weights + Adam
    moments, and clears MTP runtime LoRA slots. On restart, call
    `load_baked_mtp(config, path)` before `draft_model.load(...)`.
  - *Self-stabilizing idle hook:* `cmtp.step_idle()` runs an idle training
    burst, auto-bakes every `bake_every_steps`, and monitors post-bake
    rolling acceptance rate via `MTPAcceptanceWatchdog` — automatically
    calling `rt.rollback_mtp()` (to the previous overlay or bit-exact base
    shards) if acceptance regresses. Demo flags on `realtime_chat.py`:
    `--continual-mtp`, `--mtp-capture-topk K`, `--mtp-bake-dir DIR`,
    `--mtp-overlay PATH`, and `/mtp-idle`, `/bake-mtp`, `/rollback-mtp`.
    CPU-tested in `tests/test_continual_mtp.py` (**not yet GPU box-validated**).
- `qlora_validate_native.py` — the correctness gates: compares the
  differentiable training forward against exllamav3's own inference forward.
  Run this FIRST on any new model/architecture.
- `qlora_infer_native.py` — before/after generation with an adapter on the
  native inference path.
- `expert_demo.py` — BASE → ADAPTED → UNLOADED generation check for MoE
  routed-expert adapters, using the trainer's chat formats (gemma4-nothink,
  qwen3.5-nothink, …) and layer-split loading; greedy so unload can be
  compared byte-for-byte (see the MoE routing-tie caveat in its docstring).
- `soft_prompt.py` — set up, export and bake soft prompts (see
  [Soft prompts](#soft-prompts-soft_promptpy)).
- `merge_lora_bf16.py` — fold a trained adapter into the unquantized bf16 HF
  weights (`W += (alpha/r)·B@A`, matching the inference loader), preserving the
  shard layout so `convert.py` can requantize the result. This is the
  merge-and-requantize deploy path (baked-in adapter, no runtime LoRA). Default
  and pissa inits; rejects mixed-rank (`rank_pattern`) adapters.
- `qlora_train_bnb.py` — the bitsandbytes-NF4 comparison arm (matched
  benchmark harness; needs its own transformers+peft+bitsandbytes venv).
- `experiments/` — one-off, experiment-specific tooling (dataset generation,
  style metrics, run scripts); kept for reproducibility, not part of the
  reusable path. See its README.

## MoE models (Qwen3-MoE, Qwen3.5-MoE, Gemma4 MoE)

Supported with the std softmax top-k router (incl. Qwen3.5-MoE's shared
expert + sigmoid shared gate, and the Gemma4 MoE layout: routing + routed
experts fed from the raw post-attention residual through their own pre-norms,
routed/shared post-norms, per-expert scale). Plain
`gate_proj`/`up_proj`/`down_proj` targets adapt the dense / shared-expert
paths only; opt in to the routed
experts with `--targets ... expert_gate_proj expert_up_proj expert_down_proj`
(consider a small `--expert-r` — it's one adapter pair per expert per layer).
A layer's routed experts run stacked: one reconstruct, one pair of Hadamard
passes and one grouped GEMM per projection over every routed expert, with the
LoRA factors still one pair per expert (same adapter keys, same merge).
`--expert-loop` (`expert_loop: true`) runs them one expert at a time as the
trainer did before; quant-aware runs, `--dequant-mode legacy`, streamed
experts and expert ranks that are not a multiple of 8 take the loop on their
own.
The router is always frozen and no aux load-balancing loss is added. Caveat:
routed-expert adapters DO apply in native generation (fixed in Session 26,
box-verified end-to-end in Session 28 — `expert_demo.py` shows the trained
style at runtime on both Qwen3.5-MoE-family and Gemma4-MoE), but MoE decode is
significantly slower while such an adapter is loaded — for serving speed,
deploy by merge-and-requantize.

## Per-group learning rates (`lr_groups`)

Axolotl's `lr_groups`, for every backend (SFT single/split/DDP, EBFT, the
preference methods, GRPO): adapters whose module matches a group leave the
default param group for one at that group's LR, same schedule and weight
decay. A group selects by `modules` (substrings of the native module key --
`layers.5.`, `q_proj`, dots literal so `layers.5.` is not layer 53 -- or
`re:<regex>`) and/or `layers` (block indices, `"a-b"` ranges, or the
`global_attention` / `sliding_attention` keywords, resolved from each block's
own attention kind), AND across keys. `lr` is absolute, `lr_mul` relative to
`lr`. First matching group wins; a group that matches nothing is an error.
The motivating case is Gemma, whose few global-attention layers carry the
long-range recall that a heavy adapter trained at short context damages:

```yaml
lr: 0.00004
lr_groups:
  - name: global_attn
    layers: [global_attention]      # every full-attention block, whatever the model size
    lr: 0.00001
```

CLI form: `--lr-groups global_attn:1e-5:global_attention early:x0.5:L0-7,down_proj`
(`NAME:LR:SEL[,SEL...]`; `x0.5` = multiplier, `L5` / `L0-7` = blocks, anything
else a module substring). The trainer logs each group's tensor/param count and
LR; the per-group LRs follow the one schedule, and a resume must use the same
groups (the optimizer state is positional). CPU-tested in
`tests/test_native_llama.py` (`test_lr_groups_param_groups`).

## Trained token rows: a new-vocabulary stage (`trainable_tokens`)

A names-heavy domain (invented tribes, houses, places) tokenizes every name
into shared subword pieces -- all the tribe names end in the same two tokens
-- and the model keeps confusing them. The fix that does not resize anything
is to make the names single tokens by repurposing the model's spare
`<unusedN>` ids, give those rows a sensible start, and train ONLY those rows
before the ordinary SFT:

1. **Repurpose the tokens** -- `training/repurpose_tokens.py --model M --map
   '<unused6>=IceWing' '<unused7>=MudWing' ... --out tok/ --write` renames the
   vocab entries and registers them as added tokens (the tokenizer then matches
   the names whole in text), edits `tokenizer_config.json` /
   `added_tokens.json` to match, and verifies by re-tokenizing. Dry run by
   default; `--list` shows the spare tokens. No embedding resize: the ids
   already exist in the quantized model. CPU-tested in
   `tests/test_repurpose_tokens.py`.
2. **Stage 1, rows only** -- `trainable_tokens: [IceWing, MudWing, ...]` with
   `targets: []` and `trainable_tokens_init: {IceWing: "IceWing, an ice dragon
   tribe ...", ...}` (inline or a .json/.yaml file; the row starts at the MEAN
   of the base rows of the description's tokens). Only the `n x hidden` rows
   train (fp32 master + Adam state for n rows, not the table). On a tied model
   (Gemma) the head columns for those tokens ARE the same rows
   (`trainable_tokens_head: auto` -> tied; HF semantics, where `lm_head` and
   `embed_tokens` share one tensor), so the loss runs through the materialized
   supervised-position head with those columns swapped in, as `lora_head`
   does. Use a high `lr` (1e-3..1e-2) or `trainable_tokens_lr`. Every
   checkpoint logs each row's cosine to its init, relative move and norm
   ratio.
3. **Stage 2, the SFT** -- `resume:` the stage-1 adapter dir, keep
   `trainable_tokens` (the rows keep training and are re-exported) and set
   the usual `targets` (+ `lr_groups` above). The per-linear adapters start
   fresh (`init_lora: pissa` works), and the optimizer and schedule start
   cold since stage 1's optimizer state covers only the rows. It is a new
   run on the config's own `dataset` / `eval_dataset` (they may differ from
   stage 1's): the resume-time dataset snapshot check is skipped with a
   note, and stage 2 writes its own snapshot to its `out`.

The rows are saved to `trainable_tokens.safetensors` next to the adapter;
`LoRA.from_directory` writes them into the embedding at load time and
applies the head columns through the LM head's runtime LoRA slot as a rank-n
adapter (column deltas x a one-hot selector), so `qlora_infer_native.py`,
`--sample-every` and the realtime serving path all see them;
`merge_lora_bf16.py` writes them into the bf16 weights for a requantize.
Mutually exclusive with `train_embeddings` / `lora_embed`; single/split
backends only. Point the trainer and the inference loader at the edited
tokenizer (copy the three files into the model dir, or `--in-place`). CPU-
tested in `tests/test_native_llama.py`
(`test_trainable_token_rows_embed_and_head`).

## Soft prompts (`soft_prompt.py`)

A soft prompt is a short run of trained input vectors: a system prompt whose
"words" are learned instead of written. The model stays frozen and no LoRA is
involved. It steers what the model already knows (style, persona, a fixed
behaviour) and is poor at teaching new facts. Training runs on the
`trainable_tokens` path above; `training/soft_prompt.py` does the rest.

```bash
python training/soft_prompt.py prepare --model M --out sp/cat \
    --init-text "You are a cat. You only ever meow." --dataset cat.jsonl
python training/qlora_train.py --config sp/cat/train.yaml
python training/soft_prompt.py export --prep sp/cat --adapter sp/cat/adapter --out cat.safetensors
python training/soft_prompt.py bake --soft-prompt cat.safetensors --model M --out M-cat
```

- **prepare** picks spare `<unusedN>` tokens, puts them in a copy of the chat
  template, starts row *i* as token *i* of `--init-text`, and writes the
  training config. `--placement user` puts the tokens in front of every user
  message instead of in the system message, which keeps them closer to the
  reply on models with sliding-window attention.
- **Thinking models:** if the template opens a `<think>` block by default, the
  config turns thinking off, because a reply without reasoning would otherwise
  be cut in the middle of the tag. To train thinking too, add rows with
  `reasoning_content` and `"template_vars": {"enable_thinking": true}`.
- **export** writes one small file (16 rows of a 2560-wide model: about 80 KB).
- **bake** writes the vectors into a copy of the model, for engines with no
  soft-prompt support. It works on EXL3 quants, with no requantize, and on
  plain HF weights. A quantized embedding table is refused.
- **Per request, without baking:** `load_soft_prompt` and `to_mm_embedding`
  give an `MMEmbedding` for the generator's `embeddings=[...]`; put its
  `text_alias` where the soft prompt goes. A separate draft model cannot be
  used with it.

Quick how-to: [doc/soft_prompts.md](../doc/soft_prompts.md). CPU-tested in
`tests/test_soft_prompt.py`. No training run on a GPU yet.

## Engram training: the hashed n-gram layer of Qwen3.8-Flash-Next (`train_ple`, `train_ngram_rows`)

Qwen3.8-Flash-Next carries a hashed n-gram memory in front of its third block
(`PLELayer`, the "Engram" of DeepSeek-V4.1 with a dilated conv on top): every
token position hashes its last `ngram_size` tokens to 16 rows of a 51.2B-
parameter table, the rows project to a key per residual stream and one
value, a signed-sqrt gate against each stream decides how much of the value
to inject, and a depthwise causal conv adds local context. Up to now the
whole layer was frozen on the training path (the table is quantized and
streamed from disk; the projections were deliberately unselectable). Three
knobs now train it, all on the native single/split backend:

- **`targets: [ple_key_proj, ple_value_proj]`** (or `ple_proj` for both) --
  an ordinary LoRA on the key / value projections of the lookup, at the run's
  `r` / `alpha`, selectable in `lr_groups` like any module (`modules:
  [ple_]`). Saved in `adapter_model.safetensors` with the other targets; the
  inference layer's fused kernel falls back to its op-by-op form while an
  adapter sits in those projections' runtime slots, so live samples,
  `qlora_infer_native.py` and `LoRA.from_directory` all see it, and
  `merge_lora_bf16.py` merges it.
- **`train_ple: true`** -- full fine-tune of the layer's small tensors: the
  three grouped norm weights (key / query / conv, `(1 + w)` offsets) and the
  conv kernel, ~0.1M params as fp32 masters in their own no-decay group
  (`ple_lr`, default `lr`). Saved to `ple_modules.safetensors`;
  `LoRA.from_directory` writes them into the module (originals restored on
  unload), the merge script writes them over the base tensors of the same
  name. Every checkpoint logs each tensor's relative move from its loaded
  value.
- **`train_ngram_rows: true`** -- the memory itself. After tokenization the
  trainer hashes the whole training set through the layer's own n-gram
  hashing, takes the unique table rows it touches (a resumed adapter's rows
  join the set) and allocates one zero-initialized fp32 DELTA row per table
  row, `[N, 160]`, on the PLE layer's device: the forward adds the delta of
  every (position, head) whose row is in the set on top of the frozen lookup
  and leaves every other row frozen, so an eval batch or a token pair the set
  never had reads the base table. Only touched slots receive gradient. The
  rows' group has no weight decay (`ngram_rows_lr`, default `lr`; like
  embedding rows they want a high LR, 1e-3..1e-2). Cost: 16 bytes per row
  element with AdamW (delta + grad + two moments), 2.5 KB per row;
  `ngram_rows_max` (default 2M, ~5 GB) refuses a larger set with the count in
  the message -- shrink the set or use `optim: adamw8bit`. Saved to
  `ngram_rows.safetensors` as `(row id, delta)` for the rows that moved; the
  table is never written. `LoRA.from_directory` installs the deltas in the
  layer's `NGramEmbedding`, which adds them onto the decoded base rows of
  those ids in every lookup (fused and reference paths alike, RAM or disk
  streamed), so the live samples and `qlora_infer_native.py` see them; the
  merge script adds them onto an unquantized `<table>.weight` when the base
  index carries one and otherwise says so (deploy through the sidecar). Every
  checkpoint logs rows seen / moved and the relative move `|delta| / |base
  row|`.

A delta on a quantized row is the same construction as a LoRA on a quantized
linear: the base stays as converted, the correction rides beside it. Resume
keeps the row set (`resume:` an adapter dir re-reads its `ngram_rows`
sidecar before allocating). Not available on DDP / the preference and GRPO
backends; sample packing is already refused on this model. CPU-tested in
`tests/test_ple_train.py` (`test_ngram_rows_delta_training`,
`test_train_ple_params_get_grad`, `test_row_delta_helper`). Box-tested
2026-11-02 on the 2.05 bpw pack, one 24 GB card, `stream_experts` +
`ngram_ram`: 1 epoch of a 1.7k-row chat set, held-out loss 2.20 -> 1.69,
188k rows moved, 9 GB peak VRAM, 53 min; the saved adapter + `ngram_rows`
sidecar load through `LoRA.from_directory` and unload cleanly. Whether the
rows memorize *content* (facts from the training text) is not measured yet.
`sample_every` stays 0 with `stream_experts` (live samples need resident
experts); check the live install by generating with the adapter afterwards.

```yaml
# Engram stage on Qwen3.8-Flash-Next: the memory + its projections, nothing else
model: /models/Qwen3.8-Flash-Next-exl3-2.05bpw_h4_ng4
parallel: single
stream_experts: true
sample_every: 0
targets: [ple_key_proj, ple_value_proj]
r: 16
alpha: 16
train_ple: true
train_ngram_rows: true
ngram_rows_lr: 0.003
ngram_rows_max: 2000000
lr: 0.0001
weight_decay: 0.0
```

## MTP (multi-token prediction) head training


Qwen3.5/3.6 checkpoints ship a one-block MTP head -- the self-speculative
draft the generator runs with `draft_model = Model.from_config(config,
component="mtp")`. It is a separate component model that `qlora_train_native.py`
otherwise never loads, and its linears sit outside the trunk's `--targets`
matching entirely, so by default an adapter never touches it. Fine-tuning the
trunk shifts the hidden states the head reads, so a stale head's draft
acceptance rate drifts down; `--mtp-targets` retrains it.

- **What trains.** `--mtp-targets [LEAF ...]` loads the head (on the trunk's
  output device; `--mtp-device` to override) and adapts the named leaves
  INSIDE it: the same vocabulary as `--targets` (`q_proj` ... `down_proj`,
  `expert_*` on the MoE head) plus `fc`, the head's `[2d -> d]` input
  projection. A bare `--mtp-targets` = the default attn+mlp list + `fc`.
  `--targets` and `--mtp-targets` are disjoint: neither reaches into the
  other's model, so `--targets --mtp-targets` (an empty trunk list) trains
  **only the MTP tensors**.
- **The loss.** The head's own next-token CE through the shared LM head: at
  position `i` it sees the trunk's final-norm state from `i-1` plus token
  `i`'s embedding and predicts token `i+1` -- exactly the generator's draft
  wiring (`cat(zero_carry, target_hidden[:, :-1])`; a zero carry at position
  0 and at every packed document start). Trunk training jointly: `loss =
  trunk + --mtp-loss-weight * mtp` (the log line shows both). Head only: the
  head's loss *is* the loss, and the trunk runs under `no_grad` (no
  checkpointing, no saved activations -- a cheap run). The eval / best-val
  loss follows the same composition.
- **Two-stage recipe (recommended).** Train the trunk as usual, then fit the
  head to the tuned trunk it will draft for:
  ```
  # stage 1: trunk
  python training/qlora_train_native.py --model M --targets q_proj k_proj v_proj o_proj \
      gate_proj up_proj down_proj ... --out out/trunk
  # stage 2: head, trunk adapter loaded and frozen (same --r/--targets as stage 1)
  python training/qlora_train_native.py --model M --resume out/trunk --freeze-trunk \
      --targets q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
      --mtp-targets ... --out out/trunk_mtp
  ```
  `--freeze-trunk` keeps the resumed trunk adapters applied (and re-exported)
  but out of the optimizer; the optimizer starts cold. Or train both at once
  in one run (`--targets ... --mtp-targets`), which costs a second head pass
  per step.
- **The adapter.** One dir: the head's tensors sit in the same
  `adapter_model.safetensors` under their own `mtp.layers.N...` / `mtp.fc`
  keys (`adapter_config.json` records `mtp_target_modules`). The runtime
  loader matches keys by module suffix, so `LoRA.from_directory(model, dir)`
  applies the trunk's and skips the head's, and `LoRA.from_directory(
  draft_model, dir)` the reverse -- `qlora_infer_native.py --mtp` does both
  per arm and prints the arm's draft acceptance rate, the number a retrained
  head is meant to move. Resuming a trunk-only checkpoint into an MTP run
  starts the head's adapters fresh (a note is printed).
- **Gate first.** `qlora_validate_native.py --check-mtp` compares the native
  head forward against the inference draft path on the real quant; run it
  before the first `--mtp-targets` run on a new model. Layout supported: the
  Qwen3.5/3.6 head (two pre-fc norms + `fc` over `[embedding | trunk state]`,
  N TransformerBlocks, final norm); the DeepSeek/GLM pre-norm-residual heads
  and the Qwen3.8 hyper-connection head are rejected loudly. Not wired into
  the DDP / preference / EBFT trainers; the realtime coordinator trains it
  through `train_mtp` (see `realtime_chat.py` above). Not
  combinable with `--vision` image batches. **Not yet box-validated** -- the
  CPU test (`tests/test_native_llama.py`) checks the forward against an
  independent reference, the `--check-mtp` gate is the on-box proof.

## MuseGlimmer

Built but NOT box-validated yet — run `qlora_validate_native.py` against the
quant before spending a run on it. The text tower rides the existing feature
path (full-width attention output gate keyed `self_attn.gate_proj` like AFMoE,
unweighted q/k-norm with the `qk_scale_factor` folded into `sm_scale`, Gemma
sandwich norms, per-layer RoPE theta with NoPE on the full-attention layers,
sliding window on the rest). Two things were specific to it and are handled
outside the block: the unweighted **norm on the token embeddings**
(`embed_tokens.embed_norm`, applied by the native forward right after the
embedding lookup) and the head's **logit pre-scale** (`output_multiplier`,
folded into the head input so every head path — materialized logits, the
trainable/LoRA head, both fused-CE heads — gets it before the softcap).

Data side: use `--prompt-format jinja`. Muse is Harmony-like — a turn ends with
`<|eot|>` (not the EOS) and an assistant turn opens with a
`to=user<|message|>` recipient header — so the model's own chat template is the
only renderer that gets both the header masking and the stop token right. (The
`auto` fallback now picks `<|eot|>` too, but it is single-turn and emits no
recipient header.) The vision tower is not built or trained; text only.

## Docs

- `doc/ebft.md` — Energy-Based Fine-Tuning: design decisions, what's verified,
  how to run, and open work. Standalone context-refresh doc for the EBFT path.
