"""Distillation trainer: KD loss scale, teacher/student layer pairing, hook hygiene."""

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from subq_audio.surgery import LayerWiseDistillationTrainer, bypass_transformer_with_subq
from .test_surgery_and_caching import MockTransformerModel


def _pair(student_layers=2, teacher_layers=2):
    torch.manual_seed(0)
    teacher = MockTransformerModel(vocab_size=50, hidden_size=32, num_layers=teacher_layers)
    student = MockTransformerModel(vocab_size=50, hidden_size=32, num_layers=student_layers)
    bypass_transformer_with_subq(student, target_select_suffixes=("self_attn",))
    return teacher, student


def test_kd_loss_is_per_token_not_per_sequence():
    # batchmean over [B, T, V] divides by B only, so the loss would grow with T and
    # dominate the per-token cross-entropy it is mixed with.
    teacher, student = _pair()
    trainer = LayerWiseDistillationTrainer(teacher, student, temperature=1.0, use_amp=False)
    opt = torch.optim.SGD(student.parameters(), lr=0.0)
    ids = torch.randint(0, 50, (2, 24))

    with torch.no_grad():
        t_logits = teacher.eval()(ids)
        s_logits = student.train()(ids)
    per_token = F.kl_div(
        F.log_softmax(s_logits, -1).reshape(-1, 50),
        F.softmax(t_logits, -1).reshape(-1, 50),
        reduction="batchmean",
    ).item()

    metrics = trainer.train_stage2_step(ids, opt)
    assert metrics["kd_loss"] == pytest.approx(per_token, rel=1e-4)


class _TeacherSkippingFirstAttention(MockTransformerModel):
    def forward(self, input_ids):
        x = self.embedding(input_ids)
        for i, layer in enumerate(self.layers):
            if i > 0:
                x = x + layer["self_attn"](x)
            x = x + layer["mlp"](x)
        return self.lm_head(x)


def test_stage1_pairs_layers_by_name_when_teacher_skips_one():
    # Pairing by hook-firing order matched student layer 0 with teacher layer 1 as soon as
    # one teacher block did not run.
    torch.manual_seed(0)
    teacher = _TeacherSkippingFirstAttention(vocab_size=50, hidden_size=32, num_layers=3)
    student = MockTransformerModel(vocab_size=50, hidden_size=32, num_layers=3)
    student.load_state_dict(teacher.state_dict())
    bypass_transformer_with_subq(student, target_select_suffixes=("self_attn",))
    trainer = LayerWiseDistillationTrainer(teacher, student, lambda_cos=0.5, use_amp=False)
    trainer._freeze_non_attention_student_parameters()
    opt = torch.optim.SGD([p for p in student.parameters() if p.requires_grad], lr=0.0)
    ids = torch.randint(0, 50, (2, 8))

    captured = {"t": {}, "s": {}}
    handles = []
    for name in ("layers.1.self_attn", "layers.2.self_attn"):
        handles.append(teacher.get_submodule(name).register_forward_hook(
            lambda m, i, o, n=name: captured["t"].__setitem__(n, o[0] if isinstance(o, tuple) else o)))
        handles.append(student.get_submodule(name).register_forward_hook(
            lambda m, i, o, n=name: captured["s"].__setitem__(n, o[0] if isinstance(o, tuple) else o)))

    metrics = trainer.train_stage1_step(ids, opt)
    for h in handles:
        h.remove()

    expected = 0.0
    for name in ("layers.1.self_attn", "layers.2.self_attn"):
        t, s = captured["t"][name], captured["s"][name]
        expected += F.mse_loss(s, t).item() + 0.5 * (1.0 - F.cosine_similarity(s, t, dim=-1).mean().item())
    expected /= 2

    assert metrics["layers_aligned"] == 2
    assert metrics["loss"] == pytest.approx(expected, rel=1e-4)


def test_stage2_does_not_accumulate_hook_outputs():
    # Hooks fire on every forward; stage 2 never read them, so activations and their
    # autograd graphs were retained for the life of the trainer.
    teacher, student = _pair()
    trainer = LayerWiseDistillationTrainer(teacher, student, use_amp=False)
    opt = torch.optim.SGD(student.parameters(), lr=0.0)
    ids = torch.randint(0, 50, (2, 8))
    for _ in range(3):
        trainer.train_stage2_step(ids, opt)
    assert not trainer._student_outputs
    assert not trainer._teacher_outputs
