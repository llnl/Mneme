import argparse

import pytest

from mneme.commands import BaseExecutor, Replay
from mneme.replay_stages import LaunchStage, TimingStage


@pytest.mark.parametrize("mode", [None, "on", "off"])
def test_kernel_timing_cli_selects_stage(monkeypatch, mode):
    parser = argparse.ArgumentParser()
    Replay.set_cli_args(parser)
    argv = ["-rdb", "record.json", "default<O3>", "--iterations", "7", "--warmup", "2"]
    if mode is not None:
        argv += ["--kernel-timing", mode]
    kwargs = vars(parser.parse_args(argv))
    kwargs.pop("func")

    def initialize(self, **options):
        self.stage_chain = options["stage_chain"]

    monkeypatch.setattr(BaseExecutor, "__init__", initialize)
    stage = Replay(**kwargs).stage_chain.stages[1]
    assert stage == (LaunchStage(launches=9) if mode == "off" else TimingStage(iterations=7, warmup=2))
