"""Boundary checks on the pybind11 layer: shape validation and GIL behaviour."""

import subprocess
import sys
import textwrap

import numpy as np
import pytest

from subq_audio import _C


def _rand(*shape):
    return np.random.default_rng(0).standard_normal(shape).astype(np.float32)


@pytest.mark.parametrize("bad", ["dO", "K", "V"])
def test_backward_rejects_mismatched_shapes(bad):
    # Batch, seq_len and d_model are taken from Q; a smaller tensor would be read out of bounds.
    engine = _C.SubQEngine(1024 * 1024, 0)
    shapes = {"dO": (1, 8, 4), "Q": (1, 8, 4), "K": (1, 8, 4), "V": (1, 8, 4)}
    shapes[bad] = (1, 4, 4)
    args = {name: _rand(*shape) for name, shape in shapes.items()}
    with pytest.raises(RuntimeError, match="[Ss]hape"):
        engine.backward(args["dO"], args["Q"], args["K"], args["V"], 0.9)


def test_blocking_pop_does_not_hold_the_gil():
    # A consumer blocked in pop_samples(block=True) must let a producer thread push. Run in a
    # subprocess so a regression shows up as a timeout instead of hanging the test session.
    script = textwrap.dedent(
        """
        import threading
        import numpy as np
        from subq_audio import _C

        buf = _C.AudioStreamBuffer(8)
        result = {}

        def consume():
            result["chunk"] = buf.pop_samples(True)

        consumer = threading.Thread(target=consume)
        consumer.start()
        threading.Event().wait(0.3)
        buf.push_samples(np.ones(4, dtype=np.float32), 7)
        consumer.join(10)
        assert not consumer.is_alive(), "consumer still blocked"
        timestamp, samples = result["chunk"]
        assert timestamp == 7 and samples.tolist() == [1.0] * 4
        """
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr


def test_engine_construction_does_not_change_float_environment():
    # Flush-to-zero/denormals-are-zero on the constructing thread would silently change
    # numpy/torch results for the rest of the process.
    _C.SubQEngine(1024 * 1024, 0)
    tiny = np.array([1e-40], dtype=np.float32)
    assert (tiny * np.float32(1.0))[0] != 0.0


def test_decay_clamp_is_defined_once():
    from subq_audio import engine as engine_module

    assert hasattr(_C, "DECAY_CLAMP_EPS")
    assert engine_module.DECAY_CLAMP_EPS == _C.DECAY_CLAMP_EPS


@pytest.mark.parametrize("case", ["dtype", "shape"])
def test_raw_input_check_rejects_bad_tensors(case):
    torch = pytest.importorskip("torch")
    from subq_audio.engine import AudioTransformerEngine

    eng = AudioTransformerEngine(1024 * 1024)
    q = torch.zeros(1, 8, 4)
    k = torch.zeros(1, 8, 4, dtype=torch.float64) if case == "dtype" else torch.zeros(1, 4, 4)
    expected = TypeError if case == "dtype" else ValueError
    with pytest.raises(expected):
        eng._check_raw_inputs(q, k, q.clone())


def _longest_main_thread_stall(call):
    # A pure-Python ticker measures how long the interpreter was unavailable while `call` ran.
    import threading
    import time

    worker = threading.Thread(target=call)
    stamps = [time.perf_counter()]
    worker.start()
    while worker.is_alive():
        time.sleep(0.005)
        stamps.append(time.perf_counter())
    worker.join()
    return max(b - a for a, b in zip(stamps, stamps[1:]))


@pytest.mark.parametrize("op", ["forward", "backward"])
def test_compute_releases_the_gil(op):
    import time

    engine = _C.SubQEngine(256 * 1024 * 1024, 0)
    tokens = 150000 if op == "forward" else 30000
    # A held GIL shows up as a stall as long as the call, so the call has to outlast the stall limit
    # by a clear margin. How many tokens that takes differs a lot between CPU and GPU builds.
    for _ in range(5):
        q, k, v = (_rand(1, tokens, 64) for _ in range(3))
        call = (lambda: engine.forward(q, k, v, 0.95)) if op == "forward" else (lambda: engine.backward(q, q, k, v, 0.95))
        t0 = time.perf_counter()
        call()
        elapsed = time.perf_counter() - t0
        if elapsed >= 0.25:
            break
        tokens *= 2
    assert elapsed >= 0.25, f"workload too small to observe a stall ({elapsed:.3f}s for {tokens} tokens)"
    assert _longest_main_thread_stall(call) < max(0.1, elapsed / 3)


def test_concurrent_calls_on_one_engine_serialize_without_deadlock():
    # Releasing the GIL must not let a thread hold the arena mutex while waiting for the GIL.
    import threading

    engine = _C.SubQEngine(32 * 1024 * 1024, 0)
    q, k, v = (_rand(2, 4000, 16) for _ in range(3))
    expected = engine.forward(q, k, v, 0.9)
    results, errors = [], []

    def run():
        try:
            for _ in range(5):
                results.append(engine.forward(q, k, v, 0.9))
                engine.backward(q, q, k, v, 0.9)
        except Exception as exc:  # surfaced in the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not any(t.is_alive() for t in threads), "deadlock"
    assert not errors, errors
    assert len(results) == 20
    assert all(np.array_equal(r, expected) for r in results)


def test_device_info_reports_fp32_compute():
    # bfloat16_supported is a hardware flag; consumers need to know the kernels do not use it.
    info = _C.get_device_info()
    assert info["compute_precision"] == "FP32"
