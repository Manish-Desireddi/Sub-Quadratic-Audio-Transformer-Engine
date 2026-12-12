"""CLI chunk-size limits: an oversized --seq-len must fail with a message, not abort."""


def test_seq_len_above_chunk_capacity_is_rejected_with_a_message(cli_runner):
    # The ring buffer slots hold AUDIO_CHUNK_CAPACITY (16384) samples. A larger --seq-len used to
    # throw inside a producer thread, which terminates the process with no output.
    res = cli_runner(["--benchmark", "--seq-len", "32768", "-n", "2", "--warmup-iters", "1"])
    assert res["returncode"] == 1, res
    assert "--seq-len" in res["stderr"] and "16384" in res["stderr"], res["stderr"]


def test_seq_len_at_chunk_capacity_runs(cli_runner):
    res = cli_runner(["--benchmark", "--seq-len", "16384", "-n", "2", "--warmup-iters", "1"], timeout_sec=120)
    assert res["returncode"] == 0, res["stderr"]
