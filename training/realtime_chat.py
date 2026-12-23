"""
Interactive demo of real-time (inference-time) QLoRA training.

One loaded EXL3 model both chats and learns: generation runs through the
normal exllamav3 Generator with the adapter live in the runtime LoRA slots,
and any sample you feed it trains the same adapter in place
(:class:`exllamav3.training.RealtimeQLoRA`) -- no reload, no second model
copy. The page table is nuked on every adapter update (the config-option
default; see the realtime module docstring for the adapter-free-KV
alternative), so the next generation runs with fresh state under the updated
weights.

Usage:
    python training/realtime_chat.py --model /path/to/exl3-model \
        --checkpoint-dir out/realtime_demo

Chat normally at the prompt. Commands:

    /learn <text>      Replace the assistant's LAST reply with <text> and
                       train on the corrected conversation (the whole point:
                       correct the model and watch the correction stick).
    /prefer <text>     DPO: train on one preference pair -- <text> is the
                       CHOSEN reply, the assistant's last reply the REJECTED
                       one, the conversation before it the prompt. The
                       history then continues with <text>.
    /good, /bad        KTO: label the assistant's last reply desirable /
                       undesirable and train on that single unpaired row
                       (a /bad reply stays in the history; /learn or /prefer
                       to replace it).
    /again             Re-ask the last user message (compare before/after).
    /ingest <file>     Train through a JSONL file of samples; each line is a
                       dict in any ingest form: {"messages": [...]},
                       {"prompt", "response"}, {"text"}, pre-tokenized, or
                       the TRL explicit-prompt preference forms
                       {"prompt", "chosen", "rejected"} (DPO) and
                       {"prompt", "completion", "label"} (KTO) -- prompt as
                       a message list (rendered through the chat template)
                       or a rendered string, completions as strings or
                       assistant message lists.
    /image <path>      (--vision) Attach an image to your NEXT message: the
                       next plain line is sent as a user turn carrying the
                       image(s) + text, exactly as a VLM API request would.
                       Every later /learn, /prefer, /good, /bad on that
                       conversation trains WITH the pixels (frozen vision
                       tower, features spliced at the image positions --
                       the offline `vision: true` recipe, in place).
    /lr <value>        Set the (constant) learning rate, e.g. /lr 5e-5.
    /checkpoint        Write a timestamped adapter checkpoint now.
    /unload            Remove the adapter from generation (compare to base).
    /reload            Re-apply the adapter to generation.
    /reset             Clear the conversation history.
    /stats             Optimizer step count / samples seen / lr.
    /quit              Exit.

Prompts are rendered through the model directory's own Jinja chat template
(the same one inference servers use), and `/learn` / `/ingest` messages
samples train with exact per-turn loss masks via the same template
(training/chat_jinja.py) -- assistant turns supervised, everything else
masked. Preference samples (`/prefer`, `/good`, `/bad`, the DPO/KTO ingest
forms) render their prompt through the same template with the generation
prompt appended and score only the completion (+ the template's own
turn-close), the frozen base serving as the DPO/KTO reference model (adapters
disabled, no second copy). Preference LRs typically run 10-100x below SFT
(--lr 5e-6 .. 5e-5), and KTO's KL reference point needs --batch >= 2 (only
reachable through /ingest files; the single-row /good and /bad train with
KL = 0, i.e. the apo_zero_unpaired loss). This script is also the reference
wiring for hooking RealtimeQLoRA
into a server backend (e.g. tabbyAPI's backends/exllamav3/model.py): the
pieces marked [integration] below are exactly what a backend needs to add.

Vision (--vision, VLM bases: Qwen2.5/3/3.5-VL, Gemma3/4, Mistral3): the
model's own vision tower is loaded next to the text trunk and serves BOTH
sides -- generation (`get_image_embeddings` -> MMEmbedding, the generator's
`embeddings=` argument) and training (the same forward's features, cached in
`VisionEncoder`, spliced into the differentiable forward by RealtimeQLoRA's
`vision=` service, training/vision_data.py's `VisionData`). One tower forward
per image feeds both. Samples in `/ingest` files carry images as OpenAI
content parts (`{"type": "image", "path": ...}` next to the text part;
relative paths resolve against the file's directory). Without --vision an
image-bearing sample is refused rather than trained text-only -- see the
realtime module docstring for why that silently trains the wrong thing. The
tower is an aux component: parked out of VRAM for each ingest's training
forwards (after the samples' features are encoded), restored for serving.
--vision is not combinable with --mtp (the generator refuses image
embeddings while drafting).

Head-only training (--lora-head, --mtp-targets, --serving-trunk): with
`--targets` given EMPTY nothing in the trunk trains. `--lora-head` adapts the
LM output head (live in generation after every ingest); `--mtp --mtp-targets`
adapts the MTP draft head the generator speculates with, which then stays in
VRAM during ingests instead of being parked. `--serving-trunk` (head-only
runs) takes the trunk state from the inference forward, which is the one
trunk that runs on a model loaded with the inference CPU expert offload
(EXL3_MOE_CPU_OFFLOAD / EXL3_MOE_CPU_SPLIT in the environment):

    EXL3_MOE_CPU_SPLIT=96 python training/realtime_chat.py --model M \
        --targets --lora-head --serving-trunk

Head-only ingests take SFT samples only (no /good, /bad or preference rows).
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from exllamav3 import Config, Model, Cache, Tokenizer, Generator  # noqa: E402
from exllamav3.training.realtime import RealtimeQLoRA, RealtimeConfig  # noqa: E402
from chat_jinja import (jinja_renderers, tokenizer_special_tokens,  # noqa: E402
                        extract_rich_turns, row_template_extras,
                        parse_template_vars)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--model", required=True, help="EXL3 model directory")
    p.add_argument("--adapter", default=None,
                   help="resume from an adapter/checkpoint directory")
    p.add_argument("--cache-size", type=int, default=8192,
                   help="KV cache size in tokens (default 8192)")
    p.add_argument("--system", default=None, help="system prompt")
    p.add_argument("--template-vars", default=None,
                   help='JSON template vars, e.g. \'{"enable_thinking": false}\'')
    p.add_argument("--max-new-tokens", type=int, default=512)
    # RealtimeConfig knobs (defaults follow the dataclass)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--targets", nargs="*", default=None,
                   help="LoRA target modules (default: all attn+mlp proj; "
                        "exclude k_proj/v_proj for an adapter-free KV cache)")
    p.add_argument("--lora-head", action="store_true",
                   help="also train a low-rank adapter on the LM OUTPUT head "
                        "(pushed live into generation). With an empty "
                        "--targets this is head-only training")
    p.add_argument("--mtp-targets", nargs="*", default=None, metavar="LEAF",
                   help="TRAIN the --mtp head: leaves adapted inside it (bare "
                        "flag = the default attn+mlp list + fc). The head then "
                        "stays in VRAM during ingests")
    p.add_argument("--serving-trunk", action="store_true",
                   help="head-only runs (--targets empty, --lora-head and/or "
                        "--mtp-targets): take the trunk state from the "
                        "inference forward instead of the differentiable one. "
                        "Required on a CPU-offloaded MoE load "
                        "(EXL3_MOE_CPU_OFFLOAD / EXL3_MOE_CPU_SPLIT)")
    p.add_argument("--lr", type=float, default=1e-4,
                   help="constant learning rate (SFT default 1e-4; preference "
                        "training usually wants 5e-6 .. 5e-5)")
    p.add_argument("--batch", type=int, default=1,
                   help="samples per micro-batch (a DPO pair is 2 sequences; "
                        "KTO's KL estimate needs >= 2)")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--last-turn-only", action="store_true",
                   help="/train and messages ingests supervise only the final "
                        "assistant turn (earlier replies were trained when they "
                        "were the last one; without this every /train re-trains "
                        "the whole history). Same rule as the offline trainer's "
                        "--last-turn-only")
    p.add_argument("--span-markers", choices=("off", "unmask", "mask", "both"),
                   default="off",
                   help="in-text loss-mask markers in ingested messages: "
                        "'unmask' trains only the <unmask>..</unmask> spans of "
                        "a reply that has them, 'mask' excludes <mask>..</mask> "
                        "spans, 'both' enables both; markers are stripped. "
                        "Same rule as the offline trainer's --span-markers")
    p.add_argument("--head-vocab-chunk", type=int, default=None,
                   help="LM-head loss in vocab-column tiles of this size "
                        "(default: the coordinator's 32768; 0 = reconstruct "
                        "the whole head at once, which spikes ~12 GB on a "
                        "248k-vocab 27B and OOMs a serving card)")
    # preference (DPO / KTO) knobs -- same semantics as qlora_train_pref.py
    p.add_argument("--beta", type=float, default=0.1,
                   help="DPO/KTO inverse temperature (default 0.1)")
    p.add_argument("--dpo-loss", default="sigmoid",
                   choices=["sigmoid", "hinge", "ipo"],
                   help="DPO loss variant (sigmoid = standard/cDPO, hinge = "
                        "SLiC, ipo)")
    p.add_argument("--label-smoothing", type=float, default=0.0,
                   help="cDPO label-flip probability (sigmoid loss)")
    p.add_argument("--kto-loss", default="kto",
                   choices=["kto", "apo_zero_unpaired"],
                   help="KTO loss variant (kto = batch-KL reference point, "
                        "needs --batch >= 2; apo_zero_unpaired = no KL term)")
    p.add_argument("--desirable-weight", type=float, default=1.0,
                   help="KTO loss weight on desirable (/good) rows")
    p.add_argument("--undesirable-weight", type=float, default=1.0,
                   help="KTO loss weight on undesirable (/bad) rows")
    p.add_argument("--checkpoint-dir", default=None)
    p.add_argument("--checkpoint-every", type=int, default=0,
                   help="checkpoint every N optimizer steps (0 = manual only)")
    p.add_argument("--keep-checkpoints", type=int, default=0,
                   help="prune to newest N checkpoints (0 = keep all)")
    p.add_argument("--no-idle-offload", action="store_true",
                   help="keep the training state (fp32 masters + Adam moments) "
                        "in VRAM between ingests instead of parking it in "
                        "system RAM while only serving")
    p.add_argument("--mtp", action="store_true",
                   help="load the model's MTP head (architectures that have "
                        "one) as a draft model for speculative decoding; it "
                        "is parked out of VRAM during every ingest and "
                        "restored for serving (--no-aux-offload to keep it "
                        "resident)")
    p.add_argument("--mtp-overlay", default=None,
                   help="path to a previously baked mtp.safetensors overlay "
                        "to load on top of the base checkpoint's MTP head")
    p.add_argument("--mtp-bake-dir", default=None,
                   help="directory for versioned /bake-mtp EXL3 overlays "
                        "and clean fp32 host-RAM masters")
    p.add_argument("--continual-mtp", action="store_true",
                   help="attach ContinualMTP to the generator so completed "
                        "replies automatically buffer trunk_hidden + draft "
                        "acceptance stats for /mtp-idle training & baking")
    p.add_argument("--mtp-capture-topk", type=int, default=0,
                   help="with --continual-mtp: capture top-K target logits "
                        "per assistant token for KL distillation (0 = hard CE)")
    p.add_argument("--no-aux-offload", action="store_true",
                   help="keep aux component models (the --mtp head, the "
                        "--vision tower) in VRAM during ingests instead of "
                        "parking them")
    p.add_argument("--no-cache-offload", action="store_true",
                   help="keep the generator's KV cache allocated during "
                        "ingests instead of freeing it for the training "
                        "forwards (it is reallocated empty afterwards either way; "
                        "the page table is reset after every ingest)")
    # vision (image + text) -- same knobs as qlora_train_native.py --vision
    p.add_argument("--vision", action="store_true",
                   help="load the model's vision tower: /image attaches "
                        "pictures to the chat and every sample that carries "
                        "image content parts trains with the pixels (frozen "
                        "tower, features spliced into the text tower)")
    p.add_argument("--vision-device", default=None,
                   help="device for the vision tower (default cuda:0)")
    p.add_argument("--image-max-pixels", type=int, default=0,
                   help="downscale images to at most this many pixels before "
                        "the arch's own preprocessing (bounds the image token "
                        "count; 0 = model default)")
    p.add_argument("--vision-cache-gb", type=float, default=2.0,
                   help="CPU-RAM budget for cached image features (default 2)")
    return p.parse_args()


def main():
    args = parse_args()

    # Validate pure CLI flag combinations before spending minutes loading a
    # large (or CPU-offloaded MoE) model.
    if args.mtp_targets is not None and not args.mtp:
        raise SystemExit(" !! --mtp-targets trains the MTP head: add --mtp to load it")
    if args.mtp_overlay and not args.mtp:
        raise SystemExit(" !! --mtp-overlay needs --mtp")
    if args.continual_mtp and args.mtp_targets is None:
        raise SystemExit(" !! --continual-mtp needs --mtp --mtp-targets")
    if args.vision and args.mtp:
        raise SystemExit(" !! --vision is not combinable with --mtp (the "
                         "generator refuses image embeddings while drafting)")
    if args.serving_trunk and args.vision:
        raise SystemExit(" !! --serving-trunk is text-only and cannot be combined with --vision")
    if args.serving_trunk and (args.targets != [] or not (
            args.lora_head or args.mtp_targets is not None)):
        raise SystemExit(" !! --serving-trunk is head-only: pass an empty --targets "
                         "plus --lora-head and/or --mtp-targets")

    # -- ordinary exllamav3 serving setup (nothing realtime-specific yet) --
    config = Config.from_directory(args.model)
    model = Model.from_config(config)
    draft_model, draft_cache = None, None
    if args.mtp:
        if "mtp" not in config.model_classes:
            raise SystemExit(f" !! --mtp: {config.architecture} does not "
                             f"define an MTP head")
        if args.mtp_overlay:
            from exllamav3.training import load_baked_mtp
            n_ovr = load_baked_mtp(config, args.mtp_overlay)
            print(f" -- loaded baked MTP overlay ({n_ovr} tensors): {args.mtp_overlay}")
        draft_model = Model.from_config(config, component="mtp")
    # R3-41: resolve MTP draft width BEFORE sizing trunk Cache(..., max_history=...)
    # so recurrent / hybrid models can rewind speculative draft tokens cleanly.
    max_history = (draft_model.caps.get("default_draft_size", 4)
                   if draft_model is not None else 0)
    cache = Cache(model, max_num_tokens=args.cache_size, max_history=max_history)
    model.load(progressbar=True)
    tokenizer = Tokenizer.from_config(config)
    if draft_model is not None:
        draft_cache = Cache(draft_model, max_num_tokens=args.cache_size,
                            max_history=max_history)
        draft_model.load(progressbar=True)
    generator = Generator(model=model, cache=cache, tokenizer=tokenizer,
                          draft_model=draft_model, draft_cache=draft_cache)

    # -- vision tower (--vision): one frozen component serving generation
    # (MMEmbedding) and training (cached ImageFeatures) alike.
    vdata, encoder = None, None
    if args.vision:
        if "vision" not in config.model_classes:
            raise SystemExit(f" !! --vision: {config.architecture} has no "
                             f"vision component (text-only model)")
        from vision_data import VisionData, resolve_placeholder_id
        from exllamav3.training.vision import VisionEncoder, downscale_image
        encoder = VisionEncoder(
            config, tokenizer, device=args.vision_device or "cuda:0",
            max_pixels=args.image_max_pixels,
            cache_bytes=int(args.vision_cache_gb * (1 << 30)), progressbar=True)
        # mrope is read off the trained net once it exists (below).
        vdata = VisionData(encoder, tokenizer, mrope=False,
                           placeholder_id=resolve_placeholder_id(config, tokenizer))

    # The model's own chat template drives BOTH prompt rendering for
    # generation and segment masking for training -- one source of truth.
    seg_build, _, eot = jinja_renderers(
        args.model, tokenizer_special_tokens(tokenizer),
        default_vars=parse_template_vars(args.template_vars))

    def render_segments(sample):
        turns = extract_rich_turns(sample["messages"])
        return seg_build(turns, **row_template_extras(sample))

    def render_prompt(sample):
        # A preference sample's conversational prompt: the history rendered
        # WITH the generation prompt, so the separately encoded completion
        # follows the assistant-turn opener exactly as it does at inference.
        turns = extract_rich_turns(sample["prompt"])
        return seg_build(turns, add_generation_prompt=True,
                         **row_template_extras(sample))

    # -- [integration] the realtime coordinator ------------------------------
    rt = RealtimeQLoRA(
        model, tokenizer,
        RealtimeConfig(
            r=args.r, alpha=args.alpha, target_modules=args.targets,
            lora_head=args.lora_head,
            train_mtp=args.mtp_targets is not None,
            # a bare --mtp-targets = the default list (+ fc)
            mtp_targets=args.mtp_targets or None,
            serving_trunk=args.serving_trunk,
            lr=args.lr, batch_size=args.batch, grad_accum=args.grad_accum,
            seq_len=args.seq_len, checkpoint_dir=args.checkpoint_dir,
            **({} if args.head_vocab_chunk is None
               else {"head_vocab_chunk": args.head_vocab_chunk}),
            checkpoint_every=args.checkpoint_every,
            keep_checkpoints=args.keep_checkpoints,
            mtp_bake_dir=args.mtp_bake_dir,
            offload_when_idle=not args.no_idle_offload,
            offload_aux_when_training=not args.no_aux_offload,
            offload_cache_when_training=not args.no_cache_offload,
            last_turn_only=args.last_turn_only,
            span_markers=args.span_markers,
            # the template's own turn-close string closes every prompt/
            # response reply and every preference completion
            eot_text=eot or "",
            beta=args.beta, dpo_loss=args.dpo_loss,
            label_smoothing=args.label_smoothing, kto_loss=args.kto_loss,
            desirable_weight=args.desirable_weight,
            undesirable_weight=args.undesirable_weight),
        adapter_dir=args.adapter,
        render_segments=render_segments,
        render_prompt=render_prompt,
        base_model_name_or_path=args.model,
        mtp_model=draft_model if args.mtp_targets is not None else None,
        vision=vdata)                # [integration] image samples train
                                     # with the pixels; None refuses them
    rt.attach_generator(generator)   # page table reset on every adapter update
    # [integration] serving-only components (the MTP head, the vision tower)
    # are parked out of VRAM while each ingest trains (the tower after the
    # ingest's image features are encoded), restored after.
    rt.attach_aux_models(draft_model, encoder.model if encoder else None)
    cmtp = None
    if args.continual_mtp:
        from exllamav3.training import ContinualMTP, ContinualMTPConfig
        cmtp = ContinualMTP(rt, ContinualMTPConfig(
            max_window_tokens=args.seq_len,
            capture_topk=args.mtp_capture_topk,
        ))
        cmtp.attach_generator(generator)
        print(f" -- continual MTP attached (window={args.seq_len}, "
              f"capture_topk={args.mtp_capture_topk})")
    print(f" -- realtime adapter: {rt.net.num_trainable():,} trainable params, "
          f"lr {rt.lr:g}, targets {' '.join(rt.net.target_modules) or '(none)'}"
          f"{', lora_head' if args.lora_head else ''}"
          f"{', mtp ' + ' '.join(rt.net.mtp_target_modules) if args.mtp_targets is not None else ''}"
          f"{', serving trunk' if args.serving_trunk else ''}")
    if vdata is not None:
        vdata.mrope = bool(rt.net.has_mrope)
        print(f" -- vision tower loaded on {encoder.device} (frozen); "
              f"mrope={vdata.mrope}, deepstack={sorted(rt.net._deepstack) or 'none'}, "
              f"bidirectional image spans={rt.net._bidir_mm}, "
              f"image_max_pixels={args.image_max_pixels or 'model default'}")

    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    # Stop on EOS and on the template's own turn-close string. The rendered
    # prompt already carries any BOS the template wants (add_bos=False below,
    # same as the offline trainer's live sampling).
    stop = [s for s in (tokenizer.eos_token_id, eot or None)
            if s is not None and s != ""]

    mmes = {}                        # image key -> MMEmbedding (serving side)

    def image_embedding(ref):
        """The generator-side MMEmbedding of one image, computed once per
        image; the same forward's features seed the training cache, so an
        image costs one tower pass however many times it is served/trained."""
        mme = mmes.get(ref.key)
        if mme is None:
            img = downscale_image(ref.load(), args.image_max_pixels)
            with rt.inference():
                mme = encoder.model.get_image_embeddings(tokenizer=tokenizer,
                                                         image=img)
            mmes[ref.key] = mme
            encoder.register_mme(ref.key, mme)
        return mme

    def generate():
        turns, embeds = messages, None
        if vdata is not None:
            # Image parts -> sentinels for the template, then each sentinel
            # -> its MMEmbedding's text alias, which the tokenizer expands
            # into the arch's image token layout (imgdesc.py's flow).
            turns, refs = vdata.flatten(messages)
            embeds = [image_embedding(r) for r in refs] or None
        prompt = "".join(t for t, _ in
                         seg_build(extract_rich_turns(turns),
                                   add_generation_prompt=True))
        if embeds:
            from vision_data import SENTINEL_FMT
            for k, mme in enumerate(embeds):
                prompt = prompt.replace(SENTINEL_FMT.format(k), mme.text_alias)
        # [integration] every generator drive holds the inference read lock,
        # so an ingest can drain in-flight requests and block new ones.
        with rt.inference():
            return generator.generate(
                prompt=prompt, max_new_tokens=args.max_new_tokens,
                stop_conditions=stop, completion_only=True, add_bos=False,
                encode_special_tokens=True, embeddings=embeds)

    def ingest(samples, **kw):
        """rt.ingest, with a refused sample (image parts without --vision,
        a malformed row) reported instead of killing the chat."""
        try:
            return rt.ingest(samples, **kw)
        except ValueError as e:
            print(f" !! {e}")
            return None

    def report(stats):
        if stats is None:
            return
        if stats.get("skipped"):
            print(f" !! skipped {stats['skipped']} sample(s) whose prompt "
                  f"alone fills --seq-len {args.seq_len} (or whose image "
                  f"layout does not fit it)")
        if stats["steps"] == 0:
            print(" -- nothing to train on")
            return
        parts = []
        if stats["mean_loss"] is not None:
            parts.append(f"sft {stats['sft_samples']} sample(s) "
                         f"loss {stats['mean_loss']:.4f}")
        if stats.get("image_samples"):
            parts.append(f"{stats['image_samples']} image sample(s), "
                         f"{stats['image_tokens']} image tokens")
        if stats["dpo"]:
            d = stats["dpo"]
            parts.append(f"dpo {d['pairs']} pair(s) loss {d['loss']:.4f} "
                         f"reward acc {d['acc']:.2f} margin {d['margin']:+.3f}")
        if stats["kto"]:
            k = stats["kto"]
            rewards = ", ".join(
                f"{name} {val:+.3f}" for name, val in
                (("reward_d", k["reward_d"]), ("reward_u", k["reward_u"]))
                if val is not None)
            parts.append(f"kto {k['samples']} row(s) loss {k['loss']:.4f} "
                         f"kl {k['kl']:.3f} {rewards}")
        print(f" -- trained: {stats['steps']} step(s), "
              f"{stats['samples']} sample(s), "
              f"{stats['supervised_tokens']} supervised tokens; "
              f"{'; '.join(parts)}; "
              f"{stats['duration_s']:.1f}s (lr {stats['lr']:g}); "
              f"adapter live, cache flushed")
        for c in stats["checkpoints"]:
            print(f" -- checkpoint: {c}")

    def last_exchange():
        """(prompt messages, last assistant reply) for the preference
        commands, or None when there is no reply to judge yet."""
        if not messages or messages[-1]["role"] != "assistant":
            return None
        return list(messages[:-1]), messages[-1]["content"]

    pending_images = []              # /image paths for the next user turn
    print("Chat away. /learn <corrected reply> trains on a correction (SFT), "
          "/prefer <better reply> on a preference pair (DPO), /good and /bad "
          "label the last reply (KTO)"
          + ("; /image <path> attaches a picture to your next message"
             if vdata is not None else "")
          + "; /quit exits; see --help for all commands.")
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue

        if line.startswith("/"):
            cmd, _, rest = line.partition(" ")
            rest = rest.strip()
            if cmd == "/quit":
                break
            elif cmd == "/reset":
                messages = messages[:1] if args.system else []
                pending_images = []
                print(" -- conversation cleared")
            elif cmd == "/lr":
                try:
                    rt.lr = float(rest)
                    print(f" -- lr = {rt.lr:g}")
                except ValueError:
                    print(" !! usage: /lr 5e-5")
            elif cmd == "/stats":
                print(f" -- step {rt.step}, samples seen {rt.samples_seen}, "
                      f"lr {rt.lr:g}")
                if cmtp is not None:
                    st = cmtp.stats()
                    wd = st["watchdog"]
                    rate = (f"{wd['rolling_rate']*100:.1f}%"
                            if wd["rolling_rate"] is not None else "n/a")
                    print(f" -- continual MTP: buffered {st['buffered_turns']} "
                          f"turn(s) ({st['buffered_bytes'] / (1 << 20):.1f} MiB), "
                          f"accept {rate}, steps_since_bake {st['steps_since_bake']}")
            elif cmd == "/bake-mtp":
                try:
                    rec = (cmtp.bake(out_path=rest or None)
                           if cmtp is not None
                           else rt.bake_mtp(out_path=rest or None))
                    print(f" -- baked MTP #{rec['bake_id']}: {rec['num_linears']} "
                          f"linear(s) in {rec['duration_s']:.2f}s"
                          + (f" -> {rec['path']}" if rec.get("path") else " (in-memory)"))
                except Exception as e:
                    print(f" !! bake failed: {e}")
            elif cmd == "/rollback-mtp":
                try:
                    rec = (cmtp.rollback(overlay_path=rest or None)
                           if cmtp is not None
                           else rt.rollback_mtp(overlay_path=rest or None))
                    print(f" -- rolled back MTP -> {rec['rolled_back_to']}")
                except Exception as e:
                    print(f" !! rollback failed: {e}")
            elif cmd == "/mtp-idle":
                if cmtp is None:
                    print(" !! /mtp-idle needs --continual-mtp")
                    continue
                res = cmtp.step_idle(force_train=True)
                if res["rolled_back"] is not None:
                    print(f" -- watchdog rolled back MTP -> "
                          f"{res['rolled_back']['rolled_back_to']}")
                if res["trained"] is not None:
                    report(res["trained"])
                elif res["rolled_back"] is None:
                    print(" -- continual MTP buffer empty")
                if res["baked"] is not None:
                    b = res["baked"]
                    print(f" -- auto-baked MTP #{b['bake_id']} in "
                          f"{b['duration_s']:.2f}s"
                          + (f" -> {b['path']}" if b.get("path") else ""))
            elif cmd == "/checkpoint":
                try:
                    print(f" -- checkpoint: {rt.checkpoint()}")
                except ValueError as e:
                    print(f" !! {e} (pass --checkpoint-dir)")
            elif cmd == "/unload":
                rt.unload_from_inference()
                print(" -- adapter removed from generation (base model)")
            elif cmd == "/reload":
                rt.sync_to_inference()
                print(" -- adapter re-applied to generation")
            elif cmd == "/again":
                if not messages or messages[-1]["role"] != "assistant":
                    print(" !! nothing to retry")
                    continue
                messages.pop()
                response = generate()
                print(response)
                messages.append({"role": "assistant", "content": response})
            elif cmd == "/learn":
                if not rest:
                    print(" !! usage: /learn <corrected assistant reply>")
                    continue
                if not messages or messages[-1]["role"] != "assistant":
                    print(" !! no assistant reply to correct yet")
                    continue
                messages[-1] = {"role": "assistant", "content": rest}
                report(ingest([{"messages": list(messages)}]))
            elif cmd == "/prefer":
                if not rest:
                    print(" !! usage: /prefer <better assistant reply>")
                    continue
                ex = last_exchange()
                if ex is None:
                    print(" !! no assistant reply to prefer against yet")
                    continue
                prompt, rejected = ex
                # TRL explicit-prompt pair: the history is the prompt, the
                # model's own reply is rejected, the user's text is chosen.
                stats = ingest([{"prompt": prompt, "chosen": rest,
                                 "rejected": rejected}])
                report(stats)
                if stats is not None:
                    messages[-1] = {"role": "assistant", "content": rest}
            elif cmd in ("/good", "/bad"):
                ex = last_exchange()
                if ex is None:
                    print(" !! no assistant reply to label yet")
                    continue
                prompt, completion = ex
                report(ingest([{"prompt": prompt, "completion": completion,
                                   "label": cmd == "/good"}]))
            elif cmd == "/ingest":
                if not os.path.exists(rest):
                    print(f" !! no such file: {rest}")
                    continue
                with open(rest, encoding="utf8") as f:
                    samples = [json.loads(l) for l in f if l.strip()]
                # image `path` parts in the file resolve against its directory
                report(ingest(samples, image_base_dir=os.path.dirname(
                    os.path.abspath(rest))))
            elif cmd == "/image":
                if vdata is None:
                    print(" !! /image needs --vision")
                    continue
                path = os.path.abspath(os.path.expanduser(rest))
                if not rest or not os.path.isfile(path):
                    print(f" !! usage: /image <path to an image file>")
                    continue
                pending_images.append(path)
                print(f" -- image attached to your next message "
                      f"({len(pending_images)} pending)")
            else:
                print(f" !! unknown command {cmd}")
            continue

        if pending_images:
            # OpenAI content parts, the layout the training side consumes:
            # the image(s) then the text, in one user turn.
            content = ([{"type": "image", "path": p} for p in pending_images]
                       + [{"type": "text", "text": line}])
            pending_images = []
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": line})
        response = generate()
        print(response)
        messages.append({"role": "assistant", "content": response})


if __name__ == "__main__":
    main()
