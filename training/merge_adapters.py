#!/usr/bin/env python
"""Linearly merge several LoRA adapters trained on the SAME base into one adapter.

WHY THIS IS EXACT, AND WHY MERGEKIT IS NOT NEEDED. Every adapter here is a pure
delta against the same frozen base W (a pissa export folds its own scale in and
rewrites the config triple to r=2r / alpha=2r / rslora=False, so the runtime
scale resolves to alpha/r = 1.0 and the stored delta is just ``B @ A``). When the
merge weights sum to 1.0, a linear merge of the FULL models equals a linear merge
of the deltas:

    sum_i w_i (W + dW_i)  ==  W + sum_i w_i dW_i          (sum_i w_i == 1)

and a weighted sum of low-rank deltas is itself low-rank, of rank sum_i r_i. So
the merge is a CONCATENATION -- no SVD, no truncation, no error term, and no need
to materialize the bf16 base:

    A_m = vstack[ A_1 ; A_2 ; ... ]                        [sum r_i, in]
    B_m = hstack[ w_1 B_1 | w_2 B_2 | ... ]                [out, sum r_i]
    B_m @ A_m == sum_i w_i (B_i @ A_i)

Written out with r = alpha = sum r_i and rslora False, so the loader's per-module
alpha/r resolves to 1.0 again. exllamav3's LoRA loader reads each module's rank
off its own tensor shape (``lora.py:_module_scaling``), so the wider rank loads
correctly with no config surgery.

Ranks may differ between inputs -- that is the whole point of concatenating
rather than averaging. Only the module KEY SETS must match.

FP16 AND THE WEIGHTS. The factors are applied in the stored dtype. A weight is
split as (power-of-two on A) x (remainder on B), so a DYADIC weight scales both
tensors by a pure exponent shift and the merge is bit-exact (w=0.25 -> A*0.5,
B*0.5). Non-dyadic weights cannot be exact: rounding w*B back to fp16 costs
~2^-11 relative per entry, and because the rank sum has heavy cancellation --
individual B.A terms are far larger than the dW they sum to -- that lands as a
few percent of max|dW|. The --verify pass MEASURES this; read it, do not assume.
Note the only weight pair that both sums to 1.0 and scales exactly is 0.5/0.5.

--dtype float32 does NOT fix that under exllamav3: LoRA.from_directory casts
bf16/float32 tensors down to float16 on load (model/lora.py, "if tensor.dtype in
(torch.bfloat16, torch.float32)"), so a float32 file yields the identical fp16
tensors at 2x the disk and load cost. It is useful only for merged adapters
consumed by some other runtime, or as input to merge_lora_bf16.py.

Rejects rank_pattern/alpha_pattern adapters and adapters carrying embed/head
sidecars (lora_modules.safetensors / modules_to_save.safetensors), which are
scaled by a different rule and are not handled here.

Usage:
    python training/merge_adapters.py --out out/soup \
        0.50:out/folly30b_v3 \
        0.25:out/folly30b_v3/checkpoint-00000105 \
        0.25:out/folly30b_v2
"""
import argparse, json, math, os, re, sys
import torch
from safetensors.torch import load_file, save_file


def split_factor(w: float) -> tuple[float, float]:
    """Return (fa, fb) with fa*fb == w, applied to lora_A and lora_B.

    fa is always a power of two, so scaling A is exact (a pure exponent shift)
    and all representation error lands on fb. Choosing fa ~ sqrt(w) keeps each
    factor near the geometric mean, which halves how far either tensor's
    magnitudes are pushed toward the fp16 subnormal floor versus dumping the
    whole weight on B. For w an exact power of two, fb is one too and the
    merge is bit-exact."""
    if w <= 0:
        return 1.0, w
    e = math.log2(w)
    ea = math.floor(e / 2) if e == int(e) else round(e / 2)
    fa = float(2.0 ** ea)
    return fa, w / fa


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", metavar="WEIGHT:DIR",
                    help="e.g. 0.50:out/run_a 0.25:out/run_b/checkpoint-00000105")
    ap.add_argument("--out", required=True, help="output adapter dir")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--allow-unnormalized", action="store_true",
                    help="permit weights that do not sum to 1.0 (then the merge is "
                         "NOT equivalent to a full-model linear merge)")
    ap.add_argument("--rebalance", action="store_true",
                    help="re-factor the merged delta into balanced factors (QR + "
                         "small-core SVD). EXACT -- dW is already rank sum(r_i), so "
                         "nothing is truncated. Removes the block-cancellation that "
                         "amplifies fp16 rounding; use for any non-dyadic weights.")
    ap.add_argument("--verify", type=int, default=8, metavar="N",
                    help="reconstruct dW for N random modules in float64 and report "
                         "error vs the merged adapter (0 to skip)")
    args = ap.parse_args(argv)

    # --- parse and validate sources -------------------------------------------------
    srcs = []
    out_real = os.path.realpath(args.out)
    for s in args.sources:
        if ":" not in s:
            raise SystemExit(f"bad source {s!r}: expected WEIGHT:DIR")
        w, d = s.split(":", 1)
        if os.path.realpath(d) == out_real:
            raise SystemExit(f" !! --out ({args.out}) aliases source dir {d}; refusing in-place overwrite.")
        srcs.append((float(w), d))
    total = sum(w for w, _ in srcs)
    if abs(total - 1.0) > 1e-9 and not args.allow_unnormalized:
        raise SystemExit(f" !! weights sum to {total}, not 1.0. A linear model merge "
                         f"requires sum==1; pass --allow-unnormalized to override.")

    configs, mods_per_src, ranks = [], [], []
    _UNSUPPORTED_SIDECARS = (
        "lora_modules.safetensors",
        "modules_to_save.safetensors",
        "trainable_tokens.safetensors",
        "ple_modules.safetensors",
        "ngram_rows.safetensors",
    )
    for w, d in srcs:
        for bad in _UNSUPPORTED_SIDECARS:
            if os.path.exists(os.path.join(d, bad)):
                raise SystemExit(f" !! {d} carries {bad} (non-linear sidecar) -- not supported.")
        extra_st = sorted(
            fn for fn in os.listdir(d)
            if fn.endswith(".safetensors")
            and fn not in ("adapter_model.safetensors", "pissa_init.safetensors")
        )
        if extra_st:
            raise SystemExit(f" !! {d} carries unsupported safetensors sidecar(s) {extra_st}.")
        cfg = json.load(open(os.path.join(d, "adapter_config.json")))
        if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
            raise SystemExit(f" !! {d} has a rank_pattern/alpha_pattern -- not supported.")
        r, alpha = int(cfg["r"]), float(cfg["lora_alpha"])
        rs = bool(cfg.get("use_rslora", False))
        scale = alpha / (r ** 0.5 if rs else r)
        configs.append(cfg)

        ad = load_file(os.path.join(d, "adapter_model.safetensors"))
        mods: dict[str, dict[str, torch.Tensor]] = {}
        for k, t in ad.items():
            m = re.match(r"(.+)\.lora_([AB])\.weight$", k)
            if not m:
                raise SystemExit(f" !! {d}: unexpected tensor {k}")
            mods.setdefault(m.group(1), {})[m.group(2)] = t
        for mod, ab in mods.items():
            if "A" not in ab or "B" not in ab:
                raise SystemExit(f" !! {d}/{mod}: missing lora_A or lora_B")
            if ab["A"].shape[0] != ab["B"].shape[1]:
                raise SystemExit(f" !! {d}/{mod}: rank mismatch "
                                 f"A{tuple(ab['A'].shape)} B{tuple(ab['B'].shape)}")
        mods_per_src.append(mods)
        rk = next(iter(mods.values()))["A"].shape[0]
        ranks.append(rk)
        print(f"  {w:>6.4g}  {d}")
        print(f"          r={r} alpha={alpha} rslora={rs} -> stored-delta scale {scale:g}; "
              f"{len(mods)} modules at rank {rk}")
        if abs(scale - 1.0) > 1e-9:
            raise SystemExit(
                f" !! {d} has runtime scale {scale:g}, not 1.0. This merger assumes the "
                f"stored tensors ARE the delta (true for pissa exports). Rescale first.")

    keys = set(mods_per_src[0])
    for (w, d), m in zip(srcs[1:], mods_per_src[1:]):
        if set(m) != keys:
            raise SystemExit(f" !! {d} module set differs from {srcs[0][1]} "
                             f"({len(set(m) ^ keys)} keys differ)")
    base = {c.get("base_model_name_or_path") for c in configs}
    if len(base) != 1:
        print(f" !! WARNING: sources name different base models: {base}", file=sys.stderr)

    rank_out = sum(ranks)
    dtype = getattr(torch, args.dtype)
    print(f"\nmerging {len(keys)} modules, rank {'+'.join(map(str, ranks))} = {rank_out}, "
          f"dtype {args.dtype}")
    nondyadic = [w for w, _ in srcs if not (w > 0 and math.log2(w) == int(math.log2(w)))]
    if args.rebalance:
        print("  rebalance ON -- exact float64 weights, then QR + 128-core SVD")
    else:
        for (w, d), rk in zip(srcs, ranks):
            fa, fb = split_factor(w)
            exact = w > 0 and math.log2(w) == int(math.log2(w))
            print(f"  w={w:g} -> A*{fa:g}, B*{fb:g}"
                  + ("  (exact)" if exact else "  (fp rounding on B)"))
        if nondyadic and dtype == torch.float16:
            print(f" !! {len(nondyadic)} non-dyadic weight(s) {nondyadic} in fp16 without "
                  f"--rebalance: rounding is amplified by cancellation between the\n"
                  f"    concatenated blocks. Check the --verify numbers before shipping this.",
                  file=sys.stderr)

    # --- concatenate (optionally rebalance) -----------------------------------------
    # Rebalance: the concatenated factors are a valid but badly-conditioned basis for
    # dW -- the blocks nearly cancel, so per-entry fp16 rounding is amplified far above
    # 2^-11. Re-factor into balanced ones. dW is already rank <= sum(r_i), so the
    # small-core SVD is EXACT: nothing is truncated, only the basis changes.
    #   B = Qb Rb ; A^T = Qa Ra ; Rb Ra^T = U S V^h
    #   dW = B A = Qb (Rb Ra^T) Qa^T = (Qb U) S (V^h Qa^T)
    # then split sqrt(S) across the two sides so neither carries the whole magnitude.
    out: dict[str, torch.Tensor] = {}
    for mod in sorted(keys):
        acc = torch.float64 if args.rebalance else dtype
        As, Bs = [], []
        for (w, _), m in zip(srcs, mods_per_src):
            A, B = m[mod]["A"], m[mod]["B"]
            if args.rebalance:
                As.append(A.to(acc))
                Bs.append(B.to(acc) * w)          # exact in float64
            else:
                fa, fb = split_factor(w)
                As.append((A.to(dtype) * fa) if fa != 1.0 else A.to(dtype))
                Bs.append((B.to(dtype) * fb) if fb != 1.0 else B.to(dtype))
        Am = torch.cat(As, dim=0).contiguous()
        Bm = torch.cat(Bs, dim=1).contiguous()

        if args.rebalance:
            Qb, Rb = torch.linalg.qr(Bm)          # [out,R],[R,R]
            Qa, Ra = torch.linalg.qr(Am.T)        # [in,R],[R,R]
            U, S, Vh = torch.linalg.svd(Rb @ Ra.T)
            s = S.clamp_min(0).sqrt()
            Bm = (Qb @ U) * s
            Am = s[:, None] * (Vh @ Qa.T)

        out[f"{mod}.lora_A.weight"] = Am.to(dtype).contiguous()
        out[f"{mod}.lora_B.weight"] = Bm.to(dtype).contiguous()

    # --- verify against a float64 reference ------------------------------------------
    # Reported in Frobenius norm, not max-over-max: a ratio of two extremes over
    # millions of entries reads far more alarming than the typical case.
    #   err/dW      -- error relative to the whole delta
    #   err/effect  -- error relative to how far the merge MOVES you off the
    #                  heaviest single parent. This is the one that matters: it is
    #                  the noise floor on the thing the merge is supposed to test.
    if args.verify:
        import random
        random.seed(0)
        dom = max(range(len(srcs)), key=lambda i: srcs[i][0])   # heaviest source
        ROWS = 512      # verify a slice of the output dim -- float64 dW is ~1 GB whole
        se = sd = ss = 0.0
        print(f"  verify: err vs exact float64 merge; 'effect' = merge - "
              f"{os.path.basename(srcs[dom][1].rstrip('/'))} alone")
        for mod in random.sample(sorted(keys), min(args.verify, len(keys))):
            parts = [w * (m[mod]["B"][:ROWS].double() @ m[mod]["A"].double())
                     for (w, _), m in zip(srcs, mods_per_src)]
            ref = sum(parts)
            got = (out[f"{mod}.lora_B.weight"][:ROWS].double()
                   @ out[f"{mod}.lora_A.weight"].double())
            effect = ref - parts[dom] / srcs[dom][0]
            e, d, s = (got - ref).norm().item(), ref.norm().item(), effect.norm().item()
            se += e * e; sd += d * d; ss += s * s
            print(f"    {mod.split('language_model.')[-1][:44]:44} "
                  f"err/dW={e/max(d,1e-30):.2e}  err/effect={s and e/s:.2e}")
        print(f"  AGGREGATE  err/dW = {(se/sd)**0.5:.3e}   "
              f"err/effect = {(se/ss)**0.5:.3e}" if sd and ss else "")

    # --- write -----------------------------------------------------------------------
    os.makedirs(args.out, exist_ok=True)
    cfg = dict(configs[0])
    cfg["r"] = rank_out
    cfg["lora_alpha"] = float(rank_out)      # -> per-module alpha/r == 1.0 at load
    cfg["use_rslora"] = False
    cfg["init_lora"] = "merged"
    cfg.pop("init_lora_r", None)
    cfg["merge_sources"] = [{"weight": w, "dir": os.path.abspath(d), "rank": rk}
                            for (w, d), rk in zip(srcs, ranks)]
    json.dump(cfg, open(os.path.join(args.out, "adapter_config.json"), "w"), indent=2)
    save_file(out, os.path.join(args.out, "adapter_model.safetensors"),
              metadata={"format": "pt"})
    n = os.path.getsize(os.path.join(args.out, "adapter_model.safetensors"))
    print(f"\nwrote {args.out}  ({len(out)} tensors, {n/2**30:.2f} GiB, "
          f"r=alpha={rank_out}, load scale 1.0)")


if __name__ == "__main__":
    main()
