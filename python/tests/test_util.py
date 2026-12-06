import pytest
import time
from unittest.mock import patch, MagicMock

from mneme.utils import cond_time, cond_gpu_time, cond_gpu_counter


# ---------------------------------------------------------------------------
# Helper objects
# ---------------------------------------------------------------------------


class DummyConfig:
    pass


class DummyRes:
    pass


class DummySelf:
    pass


# ---------------------------------------------------------------------------
# cond_time tests
# ---------------------------------------------------------------------------


def test_cond_time_no_profile_calls_original_fn():
    """If profile=False, the decorated function behaves normally."""

    @cond_time("duration")
    def fn(self, res, config):
        return 42

    config = DummyConfig()
    res = DummyRes()
    result = fn(DummySelf(), res, config, profile=False)

    assert result == 42
    assert not hasattr(res, "duration")


def test_cond_time_profile_sets_attribute():
    """If profile=True, execution time is measured and stored."""

    @cond_time("duration")
    def fn(self, res, config):
        return "OK"

    config = DummyConfig()
    res = DummyRes()

    # Patch time.perf_counter for deterministic testing
    with patch("mneme.utils.time.perf_counter", side_effect=[1.0, 3.0]):
        result = fn(DummySelf(), res, config, profile=True)

    assert result == "OK"
    assert res.duration == 2.0  # end-start


# ---------------------------------------------------------------------------
# cond_gpu_time tests
# ---------------------------------------------------------------------------


def test_cond_gpu_time_no_profile_calls_original():
    """GPU timing is skipped when profile=False."""

    @cond_gpu_time("gpu_time")
    def fn(self, res, config, kernel_name, device_func, iterations):
        return 7

    config = DummyConfig()
    res = DummyRes()

    with patch("mneme.utils.gpu_profile_start") as start, patch(
        "mneme.utils.gpu_profile_stop"
    ) as stop:

        out = fn(DummySelf(), res, config, "kernel", None, 3, profile=False)

    assert out == 7
    start.assert_not_called()
    stop.assert_not_called()
    assert not hasattr(res, "gpu_time")


def test_cond_gpu_time_profile_records_gpu_measurements():
    """GPU start/stop functions are invoked and result stored on exp."""

    @cond_gpu_time("gpu_time")
    def fn(self, res, config, kernel_name, device_func, iterations):
        return "DONE"

    config = DummyConfig()
    res = DummyRes()

    with patch("mneme.utils.gpu_profile_start", return_value="CID") as start, patch(
        "mneme.utils.gpu_profile_stop", return_value={"cycles": 123}
    ) as stop:

        out = fn(DummySelf(), res, config, "mykernel", None, 3, profile=True)

    assert out == "DONE"
    start.assert_called_once_with("mykernel")
    stop.assert_called_once_with("CID", 3)
    assert res.gpu_time == {"cycles": 123}


# ---------------------------------------------------------------------------
# cond_gpu_counter tests
# ---------------------------------------------------------------------------


class DummyDeviceSelf:
    device_id = 7


def test_cond_gpu_counter_off_calls_original():
    """Counters are skipped when counters=False (the default)."""

    @cond_gpu_counter("counters")
    def fn(self, res, config, kernel_name, device_func, iterations):
        return 7

    res = DummyRes()

    with patch("mneme.utils.gpu_counter_start") as start, patch(
        "mneme.utils.gpu_counter_stop"
    ) as stop:
        out = fn(DummyDeviceSelf(), res, DummyConfig(), "kernel", None, 3)

    assert out == 7
    start.assert_not_called()
    stop.assert_not_called()
    assert not hasattr(res, "counters")


def test_cond_gpu_counter_on_stores_and_prints_values(capsys):
    """Start/stop are called and the values are stored on the result."""

    @cond_gpu_counter("counters")
    def fn(self, res, config, kernel_name, device_func, iterations):
        return "DONE"

    res = DummyRes()

    with patch("mneme.utils.gpu_counter_start") as start, patch(
        "mneme.utils.gpu_counter_stop", return_value=[40000.0, 40000.0, 40000.0]
    ) as stop, patch("mneme.utils.counter_metric_name", return_value="metric"):
        out = fn(
            DummyDeviceSelf(), res, DummyConfig(), "mykernel", None, 3, counters=True
        )

    assert out == "DONE"
    start.assert_called_once_with(7, 7)  # device_id, iterations + 4
    stop.assert_called_once_with(3)
    assert res.counters == {"metric": [40000.0, 40000.0, 40000.0]}
    printed = capsys.readouterr().out
    assert "mykernel" in printed
    assert "40000.0" in printed


def test_cond_gpu_counter_stops_session_when_pass_raises():
    """If the wrapped pass raises, the session is closed and the error propagates."""

    @cond_gpu_counter("counters")
    def fn(self, res, config, kernel_name, device_func, iterations):
        raise ValueError("boom")

    res = DummyRes()

    with patch("mneme.utils.gpu_counter_start"), patch(
        "mneme.utils.gpu_counter_stop"
    ) as stop:
        with pytest.raises(ValueError, match="boom"):
            fn(DummyDeviceSelf(), res, DummyConfig(), "k", None, 3, counters=True)

    stop.assert_called_once_with(3)
    assert not hasattr(res, "counters")


def test_cond_gpu_counter_ignores_stop_failure_when_pass_raises():
    """A failing stop during cleanup must not hide the original error."""

    @cond_gpu_counter("counters")
    def fn(self, res, config, kernel_name, device_func, iterations):
        raise ValueError("boom")

    with patch("mneme.utils.gpu_counter_start"), patch(
        "mneme.utils.gpu_counter_stop", side_effect=RuntimeError("stop failed")
    ):
        with pytest.raises(ValueError, match="boom"):
            fn(DummyDeviceSelf(), DummyRes(), DummyConfig(), "k", None, 3, counters=True)
