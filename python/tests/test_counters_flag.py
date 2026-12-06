import argparse

import pytest

from mneme import replay_executor as rex
from mneme.commands import Replay


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("MNEME_REPLAY_COUNTERS", raising=False)
    monkeypatch.setattr(rex, "counters_available", lambda: True)


def test_default_is_off():
    assert rex._resolve_counters(None) is False


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "on"])
def test_env_only_turns_counters_on(monkeypatch, value):
    monkeypatch.setenv("MNEME_REPLAY_COUNTERS", value)
    assert rex._resolve_counters(None) is True


@pytest.mark.parametrize("value", ["0", "false", "off"])
def test_env_only_turns_counters_off(monkeypatch, value):
    monkeypatch.setenv("MNEME_REPLAY_COUNTERS", value)
    assert rex._resolve_counters(None) is False


def test_empty_env_counts_as_unset(monkeypatch):
    monkeypatch.setenv("MNEME_REPLAY_COUNTERS", "")
    assert rex._resolve_counters(True) is True
    assert rex._resolve_counters(None) is False


def test_flag_only():
    assert rex._resolve_counters(True) is True
    assert rex._resolve_counters(False) is False


def test_flag_and_env_agree(monkeypatch):
    monkeypatch.setenv("MNEME_REPLAY_COUNTERS", "1")
    assert rex._resolve_counters(True) is True
    monkeypatch.setenv("MNEME_REPLAY_COUNTERS", "0")
    assert rex._resolve_counters(False) is False


def test_flag_on_env_off_conflicts(monkeypatch):
    monkeypatch.setenv("MNEME_REPLAY_COUNTERS", "0")
    with pytest.raises(rex.CounterSettingsError, match="conflicts"):
        rex._resolve_counters(True)


def test_flag_off_env_on_conflicts(monkeypatch):
    monkeypatch.setenv("MNEME_REPLAY_COUNTERS", "1")
    with pytest.raises(rex.CounterSettingsError, match="conflicts"):
        rex._resolve_counters(False)


def test_invalid_env_value_is_an_error(monkeypatch):
    monkeypatch.setenv("MNEME_REPLAY_COUNTERS", "maybe")
    with pytest.raises(rex.CounterSettingsError, match="must be one of"):
        rex._resolve_counters(None)


def test_unavailable_build_turns_counters_off_with_warning(monkeypatch):
    warnings = []
    monkeypatch.setattr(rex, "counters_available", lambda: False)
    monkeypatch.setattr(rex.logger, "warning", warnings.append)
    assert rex._resolve_counters(True) is False
    assert len(warnings) == 1


@pytest.mark.parametrize(
    "extra, expected",
    [([], None), (["--counters"], True), (["--no-counters"], False)],
)
def test_cli_flag_parsing(extra, expected):
    parser = argparse.ArgumentParser()
    Replay.set_cli_args(parser)
    args = parser.parse_args(["-rdb", "db.json", *extra, "default<O3>"])
    assert args.counters is expected
