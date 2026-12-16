"""Mixed-precision inputs must not change the scan's accumulation dtype (fp16 state overflowed on long inputs)."""
import torch

from subq_audio.autograd import SubQLinearAttention


def test_autocast_scan_matches_fp32_and_stays_finite():
    torch.manual_seed(0)
    attn = SubQLinearAttention(hidden_size=64, num_heads=4, is_causal=False).eval()
    x = torch.randn(1, 3000, 64) * 4.0
    with torch.no_grad():
        ref, _ = attn(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out, _ = attn(x)
    assert torch.isfinite(out.float()).all()
    # bf16 projections cost accuracy; the scan itself must not add to it.
    rel = (out.float() - ref).norm() / ref.norm()
    assert rel < 0.05, rel
