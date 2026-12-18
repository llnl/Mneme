import pytest
import json
import copy
from dataclasses import dataclass, field
from typing import ClassVar, Dict, Optional
from mneme.mneme_types import (
    dim3,
    ExperimentConfiguration,
    BuildStats,
    ExperimentResult,
    StageOutcome,
    StageResult,
    StageStatus,
    LaunchResult,
    TimingResult,
    VerificationResult,
    _to_serializable,
    register_stage_result,
)


def test_launch_result_roundtrips_under_its_own_stage_kind():
    launch = LaunchResult(
        build=BuildStats(obj_size=128), reg_usage=17,
        const_mem_usage=33, local_mem_usage=44,
    )
    result = ExperimentResult({"launch": StageOutcome.completed(launch, {"launches": 5})})
    data = result.to_dict()
    assert "exec_time" not in data["stages"]["launch"]["result"]
    restored = ExperimentResult.from_dict(data)
    assert type(restored.stages["launch"].result) is LaunchResult
    assert restored == result


def test_dim3_to_dict_and_from_dict_roundtrip():
    d = dim3(7, 8, 9)
    as_dict = d.to_dict()
    assert as_dict == {"x": 7, "y": 8, "z": 9}

    d2 = dim3.from_dict(as_dict)
    assert isinstance(d2, dim3)
    assert (d2.x, d2.y, d2.z) == (7, 8, 9)


def test_to_serializable_dim3():
    d = dim3(1, 2, 3)
    assert _to_serializable(d) == {"x": 1, "y": 2, "z": 3}


def test_to_serializable_sorts_dict_keys_deterministically():
    # Key property: dict keys are sorted in the output mapping.
    obj = {"b": 2, "a": 1, "c": 3}
    ser = _to_serializable(obj)
    assert list(ser.keys()) == ["a", "b", "c"]
    assert ser == {"a": 1, "b": 2, "c": 3}


def test_to_serializable_handles_nested_containers_and_dataclasses():
    cfg = ExperimentConfiguration(
        grid=dim3(2, 1, 1),
        block=dim3(16, 2, 1),
        shared_mem=123,
        specialize=True,
        set_launch_bounds=True,
        max_threads=256,
        min_blocks_per_sm=2,
        specialize_dims=True,
        passes="default<O2>",
        codegen_opt=2,
        prune=True,
        internalize=True,
    )

    ser = _to_serializable(
        {
            "cfg": cfg,
            "list": [dim3(1, 1, 1), {"z": 3, "y": 2, "x": 1}],
            "tuple": (1, 2, dim3(9, 9, 9)),
        }
    )

    assert ser["cfg"]["grid"] == {"x": 2, "y": 1, "z": 1}
    assert ser["cfg"]["block"] == {"x": 16, "y": 2, "z": 1}
    # Ensure inner dict got sorted
    assert list(ser["list"][1].keys()) == ["x", "y", "z"]
    assert ser["tuple"] == [1, 2, {"x": 9, "y": 9, "z": 9}]


def test_experiment_configuration_to_dict_shape_and_types():
    cfg = ExperimentConfiguration(grid=dim3(4, 5, 6), block=dim3(7, 8, 9))
    d = cfg.to_dict()

    # Must be JSON-serializable (no dim3 objects left)
    json.dumps(d)

    assert d["grid"] == {"x": 4, "y": 5, "z": 6}
    assert d["block"] == {"x": 7, "y": 8, "z": 9}
    assert isinstance(d["shared_mem"], int)
    assert isinstance(d["specialize"], bool)


def test_experiment_configuration_from_dict_accepts_dim3_or_dict():
    base = ExperimentConfiguration(grid=dim3(10, 1, 1), block=dim3(32, 1, 1))
    d = base.to_dict()

    # Case 1: grid/block encoded as dicts
    cfg1 = ExperimentConfiguration.from_dict(d)
    assert (cfg1.grid.x, cfg1.grid.y, cfg1.grid.z) == (10, 1, 1)
    assert (cfg1.block.x, cfg1.block.y, cfg1.block.z) == (32, 1, 1)

    # Case 2: grid/block as actual dim3 objects in the input dict
    d2 = dict(d)
    d2["grid"] = dim3(11, 2, 3)
    d2["block"] = dim3(64, 1, 1)
    cfg2 = ExperimentConfiguration.from_dict(d2)
    assert (cfg2.grid.x, cfg2.grid.y, cfg2.grid.z) == (11, 2, 3)
    assert (cfg2.block.x, cfg2.block.y, cfg2.block.z) == (64, 1, 1)


def test_experiment_configuration_is_valid_launch_bounds_constraint():
    # Invalid: set_launch_bounds=True but max_threads smaller than block volume
    cfg = ExperimentConfiguration(
        block=dim3(16, 16, 1),  # 256 threads
        set_launch_bounds=True,
        max_threads=128,
    )
    assert cfg.is_valid() is False

    # Valid: max_threads >= block volume
    cfg2 = ExperimentConfiguration(
        block=dim3(16, 16, 1),
        set_launch_bounds=True,
        max_threads=256,
    )
    assert cfg2.is_valid() is True

    # Valid: when set_launch_bounds is False, constraint is ignored
    cfg3 = ExperimentConfiguration(
        block=dim3(32, 32, 1),
        set_launch_bounds=False,
        max_threads=1,  # meaningless in this mode
    )
    assert cfg3.is_valid() is True


def test_experiment_configuration_ground_zeroes_unused_fields_only():
    cfg = ExperimentConfiguration(
        set_launch_bounds=False,
        max_threads=999,
        min_blocks_per_sm=7,
    )
    cfg.ground()
    assert cfg.max_threads == 0
    assert cfg.min_blocks_per_sm == 0

    cfg2 = ExperimentConfiguration(
        set_launch_bounds=True,
        max_threads=888,
        min_blocks_per_sm=6,
    )
    cfg2.ground()
    assert cfg2.max_threads == 888
    assert cfg2.min_blocks_per_sm == 6


def test_experiment_configuration_hash_stable_for_equivalent_configs():
    cfg = ExperimentConfiguration(
        grid=dim3(4096, 1, 1),
        block=dim3(256, 1, 1),
        set_launch_bounds=False,
        max_threads=123,  # should be ignored after grounding
        min_blocks_per_sm=456,  # should be ignored after grounding
    )

    cfg_a = copy.deepcopy(cfg)
    cfg_b = copy.deepcopy(cfg)

    # If you *intend* hashes to be stable across "unused" fields, caller must ground().
    cfg_a.ground()
    cfg_b.ground()

    assert cfg_a.hash() == cfg_b.hash()

    # Mutating a used field should change the hash
    cfg_b.shared_mem = cfg_b.shared_mem + 1
    assert cfg_a.hash() != cfg_b.hash()


def test_experiment_configuration_hash_deterministic_across_dict_key_order():
    cfg = ExperimentConfiguration(grid=dim3(1, 2, 3), block=dim3(4, 5, 6))
    h1 = cfg.hash()

    # Build a dict with the same content but shuffled insertion order,
    # reconstruct config, and ensure hash matches.
    d = cfg.to_dict()
    shuffled = {}
    for k in ["block", "grid"] + [kk for kk in d.keys() if kk not in ("grid", "block")]:
        shuffled[k] = d[k]

    cfg2 = ExperimentConfiguration.from_dict(shuffled)
    h2 = cfg2.hash()
    assert h1 == h2


NESTED_RESULT = {
    "error": None,
    "gpu_id": 1,
    "stages": {
        "verification": {
            "status": "completed",
            "config": {},
            "result": {
                "verified": True,
                "noop_verifies": True,
            },
        },
        "timing": {
            "status": "completed",
            "config": {},
            "result": {
                "build": {
                    "preprocess_ir_time": 0.5,
                    "opt_time": 1.5,
                    "codegen_time": 2.5,
                    "obj_size": 4096,
                },
                "exec_time": [7, 8, 9],
                "const_mem_usage": 1,
                "local_mem_usage": 2,
                "reg_usage": 3,
            },
        },
    },
}


@register_stage_result
@dataclass
class CounterResult(StageResult):
    kind: ClassVar[str] = "counters"

    values: Dict[str, int] = field(default_factory=dict)
    build: Optional[BuildStats] = None


def _short_circuited_result():
    verification = VerificationResult(build=BuildStats(opt_time=1.0, obj_size=8))
    return ExperimentResult(
        {
            "verification": StageOutcome.completed(verification, {"record_build_stats": True}),
            "timing": StageOutcome.cancelled("timing", {"iterations": 3, "warmup": 2}),
        },
        chain_config={"short_circuit": True},
    )


def _failed_stage_result():
    return ExperimentResult(
        {
            "verification": StageOutcome.failed(
                "verification", "invalid pass pipeline", {"record_build_stats": False}
            ),
            "timing": StageOutcome.cancelled("timing", {"iterations": 3, "warmup": 2}),
        },
        chain_config={"short_circuit": False},
    )


@pytest.mark.parametrize(
    "make_result, statuses",
    [
        (
            lambda: ExperimentResult.from_dict(NESTED_RESULT),
            {"verification": "completed", "timing": "completed"},
        ),
        (
            _short_circuited_result,
            {"verification": "completed", "timing": "cancelled"},
        ),
        (
            _failed_stage_result,
            {"verification": "failed", "timing": "cancelled"},
        ),
        (
            lambda: ExperimentResult(
                {
                    "verification": StageOutcome.completed(VerificationResult(verified=True)),
                    "counters": StageOutcome.completed(CounterResult()),
                }
            ),
            {"verification": "completed", "counters": "completed"},
        ),
        (
            lambda: ExperimentResult(error="Worker crashed"),
            {},
        ),
    ],
    ids=[
        "both-stages",
        "timing-short-circuited",
        "failed-stage",
        "other-kind-with-default-values",
        "failed-outside-stages",
    ],
)
def test_experiment_result_to_dict_from_dict_roundtrip(make_result, statuses):
    r = make_result()
    d = r.to_dict()
    json.dumps(d)  # serializable
    assert {kind: entry["status"] for kind, entry in d["stages"].items()} == statuses
    assert list(d["stages"]) == list(statuses)

    r2 = ExperimentResult.from_dict(d)
    assert r2 == r
    assert {kind: stage.status for kind, stage in r2.stages.items()} == statuses

    if statuses.get("timing") == "completed":
        d["stages"]["timing"]["result"]["exec_time"].append(-1)
        r2.to_dict()["stages"]["timing"]["result"]["exec_time"].append(-2)
        assert r2.stages["timing"].result.exec_time == [7, 8, 9]
        assert r.stages["timing"].result.exec_time == [7, 8, 9]


@pytest.mark.parametrize(
    "verification_build",
    [None, BuildStats(1.0, 2.0, 3.0, 4)],
    ids=["default", "recorded"],
)
def test_experiment_result_nests_each_stage_build_in_its_entry(verification_build):
    verification = VerificationResult(
        build=verification_build, verified=True, noop_verifies=True
    )
    timing = TimingResult(
        build=BuildStats(
            preprocess_ir_time=0.5, opt_time=1.5, codegen_time=2.5, obj_size=4096
        ),
        exec_time=[7, 8, 9],
        const_mem_usage=1,
        local_mem_usage=2,
        reg_usage=3,
    )
    result = ExperimentResult(
        {
            "verification": StageOutcome.completed(verification),
            "timing": StageOutcome.completed(timing),
        },
        gpu_id=1,
    )
    expected = copy.deepcopy(NESTED_RESULT)
    if verification_build:
        expected["stages"]["verification"]["result"]["build"] = {
            "preprocess_ir_time": 1.0,
            "opt_time": 2.0,
            "codegen_time": 3.0,
            "obj_size": 4,
        }
    assert result.stages["verification"].result.build == verification_build
    assert result.to_dict() == expected
    assert list(result.to_dict()["stages"]["verification"]) == list(
        expected["stages"]["verification"]
    )


@pytest.mark.parametrize(
    "make_result, failed, failure_message",
    [
        (lambda: ExperimentResult.from_dict(NESTED_RESULT), False, ""),
        (_short_circuited_result, False, ""),
        (_failed_stage_result, True, "invalid pass pipeline"),
        (lambda: ExperimentResult(error="Worker crashed"), True, "Worker crashed"),
    ],
    ids=["completed", "short-circuited", "failed-stage", "failed-outside-stages"],
)
def test_experiment_result_summarizes_stage_statuses(make_result, failed, failure_message):
    r = make_result()
    assert (r.failed, r.failure_message) == (failed, failure_message)
    assert r.error == ("Worker crashed" if not r.stages else None)
    for stage in r.stages.values():
        if stage.status is not StageStatus.COMPLETED:
            assert stage.result is None


def test_experiment_result_nests_other_stage_kinds_under_their_kind():
    counters = CounterResult(build=BuildStats(obj_size=8), values={"a": 1})
    d = ExperimentResult({"counters": StageOutcome.completed(counters)}).to_dict()
    assert d["stages"] == {
        "counters": {
            "status": "completed",
            "config": {},
            "result": {
                "build": {
                    "preprocess_ir_time": 0.0,
                    "opt_time": 0.0,
                    "codegen_time": 0.0,
                    "obj_size": 8,
                },
                "values": {"a": 1},
            },
        }
    }
    assert ExperimentResult.from_dict(d).stages["counters"].result == counters

    d["stages"]["sampling"] = {"status": "cancelled", "config": {"rate": 2}}
    assert ExperimentResult.from_dict(d).stages["sampling"] == StageOutcome.cancelled(
        "sampling", {"rate": 2}
    )
    d["stages"]["sampling"] = {"status": "cancelled", "error": "boom"}
    with pytest.raises(TypeError, match="cancelled 'sampling' stage entry: error"):
        ExperimentResult.from_dict(d)
    d["stages"]["sampling"] = {"status": "completed"}
    with pytest.raises(ValueError, match="'sampling'.*import the module"):
        ExperimentResult.from_dict(d)


@register_stage_result
@dataclass
class SharedNamesResult(StageResult):
    kind: ClassVar[str] = "shared-names"
    chain_config: int = 0
    verified: bool = False
    exec_time: int = 0
    status: int = 1
    config: int = 2
    error: int = 3


def test_measurements_are_scoped_to_their_stage():
    shared = SharedNamesResult(chain_config=3, verified=False, exec_time=4)
    result = ExperimentResult(
        {
            "verification": StageOutcome.completed(VerificationResult(verified=True)),
            "timing": StageOutcome.completed(TimingResult(exec_time=[10])),
            "shared-names": StageOutcome.completed(shared),
        },
        chain_config={"short_circuit": True},
    )
    restored = ExperimentResult.from_dict(json.loads(json.dumps(result.to_dict())))
    assert restored.chain_config == {"short_circuit": True}
    assert restored.stages["verification"].result.verified is True
    assert restored.stages["timing"].result.exec_time == [10]
    assert restored.stages["shared-names"].result == shared
    assert not restored.failed


def test_failure_state_tracks_current_outcomes_and_experiment_error():
    result = ExperimentResult()
    assert not result.failed
    result.stages["timing"] = StageOutcome.failed("timing", "profiler failed")
    assert result.failed
    result.stages["timing"] = StageOutcome.completed(TimingResult())
    assert not result.failed
    result.error = "worker crashed"
    assert result.failed


def test_flat_result_preserves_measurements_after_mismatch():
    data = {
        "verified": False,
        "noop_verifies": True,
        "executed": True,
        "exec_time": [4, 5],
        "preprocess_ir_time": 0.1,
        "opt_time": 0.2,
        "codegen_time": 0.3,
        "obj_size": 42,
        "reg_usage": 10,
        "const_mem_usage": 20,
        "local_mem_usage": 30,
        "start_time": "",
        "end_time": "",
        "error": "",
    }
    result = ExperimentResult.from_dict(data)
    assert not result.failed
    assert result.stages["verification"].result == VerificationResult(
        verified=False, noop_verifies=True
    )
    assert result.stages["timing"].result == TimingResult(
        build=BuildStats(0.1, 0.2, 0.3, 42),
        exec_time=[4, 5],
        reg_usage=10,
        const_mem_usage=20,
        local_mem_usage=30,
    )
    assert ExperimentResult.from_dict(result.to_dict()) == result


def test_flat_result_skipped_timing():
    result = ExperimentResult.from_dict(
        {"verified": False, "executed": False, "exec_time": [], "error": ""}
    )
    assert not result.failed
    assert result.stages["verification"].result.verified is False
    assert result.stages["timing"] == StageOutcome.cancelled("timing")


@pytest.mark.parametrize("message", ["compile error", ""])
def test_flat_result_failure_before_verification(message):
    result = ExperimentResult.from_dict(
        {"failed": True, "executed": False, "error": message, "verified": False}
    )
    assert result.failed
    assert result.failure_message == (message or "Replay failed without an error message")
    assert result.stages == {}
