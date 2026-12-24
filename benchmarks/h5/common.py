"""Shared pieces for the H5/H6 experiments (protocol: docs/research/h5_h6_protocol.md)."""
import copy
import inspect
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
TEACHER_ID = "facebook/wav2vec2-base-960h"
# Weights only make sense with the attention definition they were trained on. Checkpoints up to
# attempt 4 carry no tag: they used the separately normalised form (ADR-0007 item 7).
OPERATOR = "bidirectional-joint-normalised"


def use_checkout_sources():
    # Run against the sources in this checkout, not whichever tree an editable install points at.
    sys.path.insert(0, str(ROOT / "python"))
    sys.meta_path[:] = [f for f in sys.meta_path if "_editable_skbc" not in type(f).__module__]


def load_split(librispeech_root: Path, split: str):
    """Returns [(flac_path, UPPERCASE transcript)] for a LibriSpeech split, sorted by id."""
    items = []
    for trans in sorted((librispeech_root / split).rglob("*.trans.txt")):
        for line in trans.read_text(encoding="utf-8").splitlines():
            uid, text = line.split(" ", 1)
            items.append((trans.parent / f"{uid}.flac", text))
    return items


def load_wave(path) -> torch.Tensor:
    wav, sr = sf.read(str(path), dtype="float32")
    assert sr == 16000, f"{path}: expected 16 kHz, got {sr}"
    wav = torch.from_numpy(np.ascontiguousarray(wav))
    return (wav - wav.mean()) / torch.sqrt(wav.var() + 1e-7)  # the model's feature-extractor normalisation


def build_teacher_and_student(device):
    from transformers import Wav2Vec2ForCTC
    from subq_audio.surgery import bypass_transformer_with_subq

    teacher = Wav2Vec2ForCTC.from_pretrained(TEACHER_ID).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = copy.deepcopy(teacher)
    # The call site unpacks 2 or 3 values depending on the transformers release.
    layer_src = inspect.getsource(type(teacher.wav2vec2.encoder.layers[0]).forward)
    arity = len(re.search(r"([\w, ]+?)\s*=\s*self\.attention\(", layer_src).group(1).split(","))
    student, info = bypass_transformer_with_subq(student, target_select_suffixes=("attention",),
                                                 return_tuple_arity=arity)
    assert len(info) == 12 and not any(i["is_causal"] for i in info), info
    return teacher, student.to(device)


@torch.no_grad()
def transcribe(model, wave: torch.Tensor, processor, device, amp=True) -> str:
    with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
        logits = model(wave[None].to(device)).logits
    return processor.batch_decode(logits.argmax(-1))[0]


def wer(refs, hyps) -> float:
    import jiwer
    return 100.0 * jiwer.wer(list(refs), list(hyps))
