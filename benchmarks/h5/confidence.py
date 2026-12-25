"""Confidence intervals for H5 and H6: per-input word errors, then a paired bootstrap over speakers.

    python benchmarks/h5/confidence.py --data <dir> --ckpt student.pt --out result.json
    python benchmarks/h5/confidence.py --analyse result.json    # recompute from the stored counts
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

H6_LENGTHS = (10, 30, 60, 120)
RESAMPLES = 10_000
SEED = 0


def group_by_speaker(items, target_seconds):
    """Consecutive utterances of one speaker joined to at least target_seconds; short tails are dropped.

    Groups stay inside a speaker (unlike evaluate.py) so that speakers can be resampled as a whole.
    """
    groups, current, seconds, speaker = [], [], 0.0, None
    for item in items:
        if item["speaker"] != speaker:
            current, seconds, speaker = [], 0.0, item["speaker"]
        current.append(item)
        seconds += item["wave"].numel() / 16000
        if seconds >= target_seconds:
            groups.append(current)
            current, seconds = [], 0.0
    return groups


def interval(rows_by_condition, statistic):
    """95 % percentile bootstrap. One draw of speakers is applied to every condition and both models."""
    speakers = sorted({r["speaker"] for rows in rows_by_condition.values() for r in rows})
    column = {s: i for i, s in enumerate(speakers)}
    counts = {}
    for name, rows in rows_by_condition.items():
        table = np.zeros((len(speakers), 3))
        for r in rows:
            table[column[r["speaker"]]] += (r["words"], r["teacher_errors"], r["student_errors"])
        counts[name] = table
    draws = np.random.default_rng(SEED).multinomial(len(speakers), [1 / len(speakers)] * len(speakers), RESAMPLES)

    def gaps(weights):
        totals = {name: weights @ table for name, table in counts.items()}
        return {name: 100 * (t[..., 2] - t[..., 1]) / t[..., 0] for name, t in totals.items()}

    samples = statistic(gaps(draws))
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"estimate": float(statistic(gaps(np.ones(len(speakers))))), "low": float(low), "high": float(high),
            "speakers": len(speakers)}


def analyse(rows):
    first, last = str(H6_LENGTHS[0]), str(H6_LENGTHS[-1])
    summary = {"h5_gap": interval({"h5": rows["utterances"]}, lambda g: g["h5"]) | {"bound": 2.0}}
    for length in H6_LENGTHS:
        summary[f"gap_{length}s"] = interval({"x": rows[str(length)]}, lambda g: g["x"]) | {"n": len(rows[str(length)])}
    summary["h6_growth"] = interval({k: rows[k] for k in (first, last)}, lambda g: g[last] - g[first]) | {"bound": 1.0}
    return summary


def score(args):
    import jiwer
    import torch
    from transformers import Wav2Vec2Processor

    import common

    common.use_checkout_sources()
    device = torch.device("cuda")
    processor = Wav2Vec2Processor.from_pretrained(common.TEACHER_ID)
    teacher, student = common.build_teacher_and_student(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    if ckpt.get("operator") != common.OPERATOR:
        raise SystemExit(f"{args.ckpt} was trained with operator {ckpt.get('operator')!r}, not {common.OPERATOR!r}")
    student.load_state_dict(ckpt["state"])
    student.eval()

    pairs = common.load_split(args.data / "LibriSpeech", args.split)
    if args.limit_speakers:
        keep = sorted({p.stem.split("-")[0] for p, _ in pairs})[: args.limit_speakers]
        pairs = [(p, t) for p, t in pairs if p.stem.split("-")[0] in keep]
    items = [{"id": p.stem, "speaker": p.stem.split("-")[0], "wave": common.load_wave(p), "text": t} for p, t in pairs]

    def errors(reference, hypothesis):
        m = jiwer.process_words(reference, hypothesis)
        return m.substitutions + m.deletions + m.insertions

    rows = {}
    for name, groups in [("utterances", [[i] for i in items])] + [(str(s), group_by_speaker(items, s)) for s in H6_LENGTHS]:
        start, rows[name] = time.time(), []
        for group in groups:
            wave, text = torch.cat([i["wave"] for i in group]), " ".join(i["text"] for i in group)
            rows[name].append({
                "id": group[0]["id"], "speaker": group[0]["speaker"], "words": len(text.split()),
                "teacher_errors": errors(text, common.transcribe(teacher, wave, processor, device)),
                "student_errors": errors(text, common.transcribe(student, wave, processor, device)),
            })
        print(name, len(rows[name]), f"{time.time() - start:.0f} s", flush=True)
    return {"split": args.split, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--split", default="test-clean")
    ap.add_argument("--limit-speakers", type=int, default=0, help="debug only")
    ap.add_argument("--analyse", type=Path, help="recompute the intervals from an existing result file")
    args = ap.parse_args()
    if args.analyse:
        print(json.dumps(analyse(json.loads(args.analyse.read_text(encoding="utf-8"))["rows"]), indent=2))
        return 0
    if not (args.data and args.ckpt and args.out):
        ap.error("--data, --ckpt and --out are required unless --analyse is given")
    result = score(args)
    summary = analyse(result["rows"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "resamples": RESAMPLES, "seed": SEED} | result), encoding="utf-8")
    print("SUMMARY", json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
