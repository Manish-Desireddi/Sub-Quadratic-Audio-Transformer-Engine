"""H5 (test-clean WER, teacher vs student) and H6 (gap vs context length). Writes JSON."""
import argparse
import json
import time
from pathlib import Path

import torch

import common

common.use_checkout_sources()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="debug only: first N test utterances")
    ap.add_argument("--h6-lengths", type=int, nargs="+", default=[10, 30, 60, 120])
    ap.add_argument("--h6-count", type=int, default=20)
    args = ap.parse_args()

    from transformers import Wav2Vec2Processor
    device = torch.device("cuda")
    processor = Wav2Vec2Processor.from_pretrained(common.TEACHER_ID)
    teacher, student = common.build_teacher_and_student(device)
    student.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=False)["state"])
    student.eval()

    items = common.load_split(args.data / "LibriSpeech", "test-clean")
    if args.limit:
        items = items[: args.limit]
    waves = [(common.load_wave(p), t) for p, t in items]

    def score(pairs):
        refs, th, sh = [], [], []
        for w, t in pairs:
            refs.append(t)
            th.append(common.transcribe(teacher, w, processor, device))
            sh.append(common.transcribe(student, w, processor, device))
        return common.wer(refs, th), common.wer(refs, sh)

    t0 = time.time()
    wt, ws = score(waves)
    h5 = {"n_utterances": len(waves), "wer_teacher": wt, "wer_student": ws, "gap": ws - wt,
          "bound": 2.0, "pass": (ws - wt) <= 2.0, "seconds": time.time() - t0}
    print("H5", h5, flush=True)

    # H6: concatenate consecutive utterances (a fixed, order-preserving grouping) to reach each length.
    h6 = {}
    for target in args.h6_lengths:
        groups, cur, cur_len = [], [], 0.0
        for w, t in waves:
            cur.append((w, t))
            cur_len += w.numel() / 16000
            if cur_len >= target:
                groups.append((torch.cat([c[0] for c in cur]), " ".join(c[1] for c in cur)))
                cur, cur_len = [], 0.0
            if len(groups) == args.h6_count:
                break
        wt, ws = score(groups)
        h6[str(target)] = {"n": len(groups), "mean_seconds": sum(g[0].numel() for g in groups) / 16000 / len(groups),
                           "wer_teacher": wt, "wer_student": ws, "gap": ws - wt}
        print("H6", target, h6[str(target)], flush=True)
    lo, hi = str(min(args.h6_lengths)), str(max(args.h6_lengths))
    h6_pass = (h6[hi]["gap"] - h6[lo]["gap"]) <= 1.0
    out = {"h5": h5, "h6": {"by_length": h6, "bound": 1.0, "pass": h6_pass,
                            "gap_growth": h6[hi]["gap"] - h6[lo]["gap"]},
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
