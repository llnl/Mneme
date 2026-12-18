import argparse

import pytest

from mneme.commands import BaseExecutor, Replay
from mneme.replay_stages import LaunchStage, TimingStage


@pytest.mark.parametrize("mode", [None, "on", "off"])
@pytest.mark.parametrize("warmup", [None, 0, 2])
def test_kernel_timing_cli_selects_stage(monkeypatch, mode, warmup):
    parser = argparse.ArgumentParser()
    Replay.set_cli_args(parser)
    argv = ["-rdb", "record.json", "default<O3>", "--iterations", "7"]
    if warmup is not None:
        argv += ["--warmup", str(warmup)]
    if mode is not None:
        argv += ["--kernel-timing", mode]
    kwargs = vars(parser.parse_args(argv))
    kwargs.pop("func")

    def initialize(self, **options):
        self.stage_chain = options["stage_chain"]

    monkeypatch.setattr(BaseExecutor, "__init__", initialize)
    stage = Replay(**kwargs).stage_chain.stages[1]
    expected_warmup = warmup if warmup is not None else (0 if mode == "off" else 2)
    assert stage == (
        LaunchStage(launches=7 + expected_warmup)
        if mode == "off"
        else TimingStage(iterations=7, warmup=expected_warmup)
    )
