"""Distil wav2vec2-base-960h into the SubQ linear-attention student on LibriSpeech dev-clean.

Stage 1: match every encoder layer's hidden states to the teacher's (MSE).
Stage 2: logit KD + CTC against the reference transcript.
Budgets are wall-clock minutes, fixed by the protocol. The final checkpoint is saved, not the best.
"""
import argparse
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import common

common.use_checkout_sources()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="directory containing LibriSpeech/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--minutes-stage1", type=float, default=50)
    ap.add_argument("--minutes-stage2", type=float, default=130)
    ap.add_argument("--max-seconds", type=float, default=16.0, help="skip longer training utterances")
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr1", type=float, default=5e-4)
    ap.add_argument("--lr2", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", type=Path, default=None, help="continue from this checkpoint's weights")
    ap.add_argument("--split", default="dev-clean", help="LibriSpeech training split; never test-clean")
    ap.add_argument("--save-every", type=float, default=0, help="minutes between crash-safety checkpoints")
    ap.add_argument("--cosine", action="store_true", help="decay the learning rate to zero over each stage")
    args = ap.parse_args()

    from transformers import Wav2Vec2Processor
    device = torch.device("cuda")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    processor = Wav2Vec2Processor.from_pretrained(common.TEACHER_ID)
    teacher, student = common.build_teacher_and_student(device)
    if args.init:
        student.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["state"])

    assert not args.split.startswith("test"), "the evaluation split must never be trained on"
    items = common.load_split(args.data / "LibriSpeech", args.split)
    # Paths, not waveforms: train-clean-100 would not fit in RAM as float32.
    import soundfile as sf
    utts = [(path, text) for path, text in items if sf.info(str(path)).frames <= args.max_seconds * 16000]
    print(f"{len(utts)} {args.split} utterances <= {args.max_seconds}s", flush=True)

    def batches():
        while True:
            random.shuffle(utts)
            for path, text in utts:
                yield common.load_wave(path), text

    stream = batches()
    scaler = torch.amp.GradScaler()
    log = []

    def run_stage(name, minutes, params, lr, loss_fn):
        for p in student.parameters():
            p.requires_grad_(False)
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        deadline = time.time() + minutes * 60
        step, t0, skipped = 0, time.time(), 0
        last_save = time.time()
        # eval(), not train(): Wav2Vec2 layerdrop (0.1) would skip layers at random, which
        # shortens hidden_states and silently misaligns the layer-wise targets.
        student.eval()
        while time.time() < deadline:
            if args.cosine:
                frac = min(1.0, (time.time() - t0) / (minutes * 60))
                for g in opt.param_groups:
                    g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * frac))
            total = 0.0
            for _ in range(args.accum):
                wave, text = next(stream)
                x = wave[None].to(device)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    t_out = teacher(x, output_hidden_states=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    s_out = student_forward(x, t_out)
                loss = loss_fn(s_out, t_out, text) / args.accum
                if not torch.isfinite(loss):  # rare fp16 overflow on one utterance; drop it, count it
                    skipped += 1
                    continue
                scaler.scale(loss).backward()
                total += loss.item()
            if not any(q.grad is not None for q in params):
                opt.zero_grad(set_to_none=True)
                continue  # every micro-batch in this step was non-finite
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            if args.save_every and time.time() - last_save > args.save_every * 60:
                torch.save({"state": student.state_dict(), "log": log, "args": vars(args)}, args.out.with_suffix(".partial.pt"))
                last_save = time.time()
            if step % 5 == 0:
                rec = {"stage": name, "step": step, "loss": total, "skipped": skipped, "elapsed_min": (time.time() - t0) / 60}
                log.append(rec)
                print(rec, flush=True)

    layers = student.wav2vec2.encoder.layers

    def student_forward(x, t_out):
        # Stage 1 is teacher-forced: layer i sees the teacher's input and is matched to the
        # teacher's output. Free-running 12 layers compound each other's error and the joint
        # loss barely moved in a pilot; per-layer targets are independent and well conditioned.
        if in_stage1[0]:
            return [layers[i](t_out.hidden_states[i]) for i in range(12)]
        return student(x)

    in_stage1 = [True]

    def stage1_loss(outs, t, text):
        total = 0.0
        for o, tgt in zip(outs, t.hidden_states[1:]):
            o = (o[0] if isinstance(o, tuple) else o).float()
            tgt = tgt.float()
            total = total + F.mse_loss(o, tgt) / tgt.var()  # relative, so layer 11's large scale does not dominate
        return total / 12

    attn_params = [p for n, p in student.named_parameters() if ".attention." in n]
    if args.minutes_stage1 > 0:
        run_stage("layerwise", args.minutes_stage1, attn_params, args.lr1, stage1_loss)

    def stage2_loss(s, t, text):
        kd = F.kl_div(F.log_softmax(s.logits.float(), -1).flatten(0, 1),
                      F.softmax(t.logits.float(), -1).flatten(0, 1), reduction="batchmean")
        labels = processor.tokenizer(text, return_tensors="pt").input_ids.to(device)
        logp = F.log_softmax(s.logits.float(), -1).transpose(0, 1)
        ctc = F.ctc_loss(logp, labels, torch.tensor([logp.shape[0]]), torch.tensor([labels.shape[1]]),
                         blank=student.config.pad_token_id, zero_infinity=True)
        return kd + 0.5 * ctc

    in_stage1[0] = False
    run_stage("kd_ctc", args.minutes_stage2, [p for p in student.parameters()], args.lr2, stage2_loss)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": student.state_dict(), "log": log, "args": vars(args)}, args.out)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
