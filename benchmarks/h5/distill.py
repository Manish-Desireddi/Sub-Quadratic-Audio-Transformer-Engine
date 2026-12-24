"""Distil wav2vec2-base-960h into the SubQ linear-attention student on a LibriSpeech training split.

Stage 1: match every encoder layer's hidden states to the teacher's (MSE).
Stage 2: logit KD + CTC against the reference transcript.
Budgets are optimizer steps, so the recipe does not depend on the GPU or on how often a hosted
session is cut off. --session-minutes pauses the run; --resume continues it. The final checkpoint is
saved, not the best. Several GPUs: torchrun --nproc_per_node=N distill.py ...
"""
import argparse
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

import common

common.use_checkout_sources()

# A resumed run must follow the recipe it started with; everything else may change between sessions.
RECIPE = ("split", "max_seconds", "steps_stage1", "steps_stage2", "accum", "lr1", "lr2", "seed", "init", "cosine")


def save_atomic(payload, path):
    # A session can be killed mid-write; the previous checkpoint has to survive that.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def reduce_gradients(params):
    # Sum, not mean: each micro-batch loss is already divided by the global accumulation count.
    # An overflow on one rank reaches every rank here, so their GradScalers stay in step.
    flat = torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).flatten() for p in params])
    dist.all_reduce(flat)
    for p, g in zip(params, flat.split([p.numel() for p in params])):
        p.grad = g.view_as(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="directory containing LibriSpeech/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps-stage1", type=int, required=True)
    ap.add_argument("--steps-stage2", type=int, required=True)
    ap.add_argument("--max-seconds", type=float, default=16.0, help="skip longer training utterances")
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr1", type=float, default=5e-4)
    ap.add_argument("--lr2", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", type=Path, default=None, help="continue from this checkpoint's weights")
    ap.add_argument("--split", default="dev-clean", help="LibriSpeech training split; never test-clean")
    ap.add_argument("--save-every", type=float, default=0, help="minutes between crash-safety checkpoints")
    ap.add_argument("--cosine", action="store_true", help="decay the learning rate to zero over each stage")
    ap.add_argument("--session-minutes", type=float, default=0, help="save and exit after this long; 0 = no limit")
    ap.add_argument("--resume", type=Path, default=None, help="continue from this .partial.pt")
    args = ap.parse_args()
    started = time.monotonic()
    recipe = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k in RECIPE}

    from transformers import Wav2Vec2Processor
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    if args.accum % world:
        raise SystemExit(f"--accum {args.accum} must be divisible by the {world} processes")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)) % torch.cuda.device_count())
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if dist.is_nccl_available() else "gloo")
    torch.manual_seed(args.seed)
    processor = Wav2Vec2Processor.from_pretrained(common.TEACHER_ID)
    teacher, student = common.build_teacher_and_student(device)
    resume = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if resume:
        if resume["operator"] != common.OPERATOR or resume["args"] != recipe:
            raise SystemExit(f"{args.resume} was started with {resume['args']} ({resume['operator']}), not {recipe}")
        student.load_state_dict(resume["state"])
    elif args.init:
        student.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["state"])

    assert not args.split.startswith("test"), "the evaluation split must never be trained on"
    items = common.load_split(args.data / "LibriSpeech", args.split)
    # Paths, not waveforms: train-clean-100 would not fit in RAM as float32.
    import soundfile as sf
    utts = [(path, text) for path, text in items if sf.info(str(path)).frames <= args.max_seconds * 16000]
    if rank == 0:
        print(f"{len(utts)} {args.split} utterances <= {args.max_seconds}s, {world} process(es)", flush=True)

    # Everything that decides what the next step does. Data order is a function of (seed, cursor),
    # so it is the same after a resume and for any number of processes.
    progress = {"stage": 0, "step": 0, "cursor": 0, "skipped": 0, "train_min": 0.0, "n_utts": len(utts)}
    scaler = torch.amp.GradScaler()
    log = []
    if resume:
        if resume["progress"]["n_utts"] != len(utts):
            raise SystemExit(f"{len(utts)} utterances here, {resume['progress']['n_utts']} when the run started")
        progress, log = resume["progress"], resume["log"]
        scaler.load_state_dict(resume["scaler"])

    order, order_epoch = [], -1

    def utterance(cursor):
        nonlocal order, order_epoch
        epoch, pos = divmod(cursor, len(utts))
        if epoch != order_epoch:
            order, order_epoch = list(range(len(utts))), epoch
            random.Random(f"{args.seed}/{epoch}").shuffle(order)
        path, text = utts[order[pos]]
        return common.load_wave(path), text

    def checkpoint(opt=None):
        payload = {"state": student.state_dict(), "log": log, "args": recipe, "operator": common.OPERATOR,
                   "progress": progress}
        if opt:
            payload |= {"opt": opt.state_dict(), "scaler": scaler.state_dict()}
        return payload

    def run_stage(index, name, steps, params, lr, loss_fn):
        """Returns False if the session limit was reached before the stage finished."""
        if progress["stage"] > index:
            return True
        for p in student.parameters():
            p.requires_grad_(False)
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        if resume and resume["progress"]["stage"] == index and "opt" in resume:
            opt.load_state_dict(resume.pop("opt"))
        last_save = time.monotonic()
        # eval(), not train(): Wav2Vec2 layerdrop (0.1) would skip layers at random, which
        # shortens hidden_states and silently misaligns the layer-wise targets.
        student.eval()
        while progress["step"] < steps:
            step_start = time.monotonic()
            if args.cosine:
                for g in opt.param_groups:
                    g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * progress["step"] / steps))
            total, skipped = 0.0, 0
            for k in range(rank, args.accum, world):
                wave, text = utterance(progress["cursor"] + k)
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
            out_of_time = args.session_minutes > 0 and time.monotonic() - started > args.session_minutes * 60
            if world > 1:
                # Clocks differ between ranks; without a shared decision one would exit and the other hang.
                stats = torch.tensor([total, skipped, out_of_time], dtype=torch.float64, device=device)
                dist.all_reduce(stats)
                total, skipped, out_of_time = stats[0].item(), int(stats[1]), bool(stats[2] > 0)
            if skipped < args.accum:
                if world > 1:
                    reduce_gradients(params)
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
            opt.zero_grad(set_to_none=True)
            progress["step"] += 1
            progress["cursor"] += args.accum
            progress["skipped"] += skipped
            progress["train_min"] += (time.monotonic() - step_start) / 60
            if progress["step"] % 5 == 0:
                rec = {"stage": name, "step": progress["step"], "loss": total, "skipped": progress["skipped"],
                       "scale": scaler.get_scale(),  # halving every step means updates are being dropped
                       "elapsed_min": progress["train_min"]}
                log.append(rec)
                if rank == 0:
                    print(rec, flush=True)
            save_due = args.save_every and time.monotonic() - last_save > args.save_every * 60
            if rank == 0 and (out_of_time or save_due):
                save_atomic(checkpoint(opt), args.out.with_suffix(".partial.pt"))
                last_save = time.monotonic()
            if out_of_time:
                if rank == 0:
                    print(f"paused in {name} at step {progress['step']}/{steps}", flush=True)
                return False
        progress["stage"], progress["step"] = index + 1, 0
        return True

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
    finished = run_stage(0, "layerwise", args.steps_stage1, attn_params, args.lr1, stage1_loss)

    def stage2_loss(s, t, text):
        kd = F.kl_div(F.log_softmax(s.logits.float(), -1).flatten(0, 1),
                      F.softmax(t.logits.float(), -1).flatten(0, 1), reduction="batchmean")
        labels = processor.tokenizer(text, return_tensors="pt").input_ids.to(device)
        logp = F.log_softmax(s.logits.float(), -1).transpose(0, 1)
        ctc = F.ctc_loss(logp, labels, torch.tensor([logp.shape[0]]), torch.tensor([labels.shape[1]]),
                         blank=student.config.pad_token_id, zero_infinity=True)
        return kd + 0.5 * ctc

    if finished:
        in_stage1[0] = False
        finished = run_stage(1, "kd_ctc", args.steps_stage2, list(student.parameters()), args.lr2, stage2_loss)
    if finished and rank == 0:
        save_atomic(checkpoint(), args.out)
        print("saved", args.out, flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
