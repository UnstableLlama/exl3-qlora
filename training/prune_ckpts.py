"""
Prune a run's checkpoint-* history to the top-N by held-out eval metric plus the
final (highest-step) checkpoint. The best-checkpoint adapter at the run root
(--save-best) is never touched.

Eval metrics are read from the training log (``[eval] step N: held-out X.XXXX``,
``pref-loss X.XXXX``, ``ce X.XXXX``, or ``reward +X.XXXX``) rather than
re-evaluated on GPU — run with checkpoint_every == eval_every so every retained
checkpoint has a matching eval.

Safety (R3-33): refuses destructive deletion if 0 checkpoints match the log or
if any non-final checkpoint is unscored, unless ``--allow-unscored`` is
explicitly passed.

Usage:
    python training/prune_ckpts.py --out out/run_dir --train-log run.log [--top 4]
    (add --dry-run to print the plan without deleting)
"""

import argparse
import os
import re
import shutil

_METRIC_PATTERNS = {
    "held-out": (re.compile(r"\[eval\] step (\d+):[^\n]*?\bheld-out ([+-]?[0-9]+(?:\.[0-9]+)?)"), False),
    "pref-loss": (re.compile(r"\[eval\] step (\d+):[^\n]*?\bpref-loss ([+-]?[0-9]+(?:\.[0-9]+)?)"), False),
    "ce": (re.compile(r"\[eval\] step (\d+):[^\n]*?\bce ([+-]?[0-9]+(?:\.[0-9]+)?)"), False),
    "reward": (re.compile(r"\[eval\] step (\d+):[^\n]*?\breward ([+-]?[0-9]+(?:\.[0-9]+)?)"), True),
}


def parse_eval_log(text: str, metric: str = "auto") -> tuple[str, dict[int, float], bool]:
    """Return ``(resolved_metric, {step: value}, higher_is_better)``."""
    if metric != "auto":
        pat, hib = _METRIC_PATTERNS[metric]
        evals = {int(m.group(1)): float(m.group(2)) for m in pat.finditer(text)}
        return metric, evals, hib
    for name in ("held-out", "pref-loss", "ce", "reward"):
        pat, hib = _METRIC_PATTERNS[name]
        evals = {int(m.group(1)): float(m.group(2)) for m in pat.finditer(text)}
        if evals:
            return name, evals, hib
    return "held-out", {}, False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="dir holding checkpoint-* subdirs")
    ap.add_argument("--train-log", required=True,
                    help="training stdout log with the [eval] lines")
    ap.add_argument("--top", type=int, default=4,
                    help="keep this many best-scoring checkpoints")
    ap.add_argument("--metric", default="auto",
                    choices=["auto", "held-out", "pref-loss", "ce", "reward"],
                    help="eval metric to rank checkpoints by (default: auto-detect)")
    ap.add_argument("--higher-is-better", action="store_true",
                    help="rank higher metric values as better (auto-set for reward)")
    ap.add_argument("--allow-unscored", action="store_true",
                    help="permit deleting checkpoints that have no matching eval score in --train-log")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    with open(args.train_log, errors="replace") as f:
        metric_name, evals, higher_is_better = parse_eval_log(f.read(), args.metric)
    if args.higher_is_better:
        higher_is_better = True

    ckpts = {}
    for name in os.listdir(args.out):
        m = re.fullmatch(r"checkpoint-(\d+)", name)
        if m and os.path.isdir(os.path.join(args.out, name)):
            ckpts[int(m.group(1))] = name
    if not ckpts:
        print(f"no checkpoint-* dirs in {args.out}; nothing to prune")
        return

    final_step = max(ckpts)
    scored = [s for s in ckpts if s in evals]
    unscored_non_final = sorted(s for s in ckpts if s not in evals and s != final_step)

    if not scored and not args.allow_unscored:
        raise SystemExit(
            f" !! refusing to prune {args.out}: 0/{len(ckpts)} checkpoints matched "
            f"metric {metric_name!r} in {args.train_log}. Check --metric / --train-log "
            f"(or pass --allow-unscored to force deletion of unscored checkpoints).")
    if unscored_non_final and not args.allow_unscored:
        raise SystemExit(
            f" !! refusing to prune {args.out}: {len(unscored_non_final)} non-final "
            f"checkpoint(s) ({unscored_non_final[:6]}) have no matching {metric_name!r} "
            f"score in {args.train_log}. Pass --allow-unscored to allow deleting them.")

    ranked = sorted(scored, key=lambda s: evals[s], reverse=higher_is_better)
    keep = set(ranked[:args.top])
    keep.add(final_step)  # the final checkpoint, regardless of its score

    print(f"{args.out}: {len(ckpts)} checkpoints, keeping {len(keep)} "
          f"(metric={metric_name}, {'max' if higher_is_better else 'min'})")
    for step in sorted(ckpts):
        val = f"{evals[step]:.4f}" if step in evals else "no eval"
        tag = "KEEP" if step in keep else "drop"
        final = "  <- final" if step == final_step else ""
        print(f"  {tag}  checkpoint-{step:<6} {metric_name} {val}{final}")
        if step not in keep and not args.dry_run:
            shutil.rmtree(os.path.join(args.out, ckpts[step]))


if __name__ == "__main__":
    main()
