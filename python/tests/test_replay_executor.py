# tests/test_replay_executor.py

import importlib
import json
import queue
import time
import types
from dataclasses import dataclass
from pathlib import Path
import pytest

from mneme import replay_stages
from mneme.mneme_types import (
    BuildStats,
    LaunchResult,
    StageOutcome,
    StageStatus,
    TimingResult,
    VerificationResult,
)
from mneme.replay_stages import BuildArtifact, TimingStage, VerificationStage


MODULE_PATH = "mneme.replay_executor"


# --------------------------
# Fakes / Test doubles
# --------------------------


class FakeSnapshot:
    """
    Snapshot returned by kernel_descr.prologue.open() / epilogue.open().
    Must have: .close(), .args, .num_args, ._state
    """

    def __init__(self, state="STATE", args=None, num_args=0, noop_verifies=False):
        self._state = state
        self.args = args if args is not None else []
        self.num_args = num_args
        self.noop_verifies = noop_verifies
        self.closed = False

    def close(self):
        self.closed = True

    def matches_unlaunched(self, other):
        return self.noop_verifies


class FakePrologueDescr:
    def __init__(self, snapshot):
        self._snapshot = snapshot
        self.fn = "prologue.mneme"

    def open(self):
        return self._snapshot


class FakeEpilogueDescr:
    def __init__(self, snapshot):
        self._snapshot = snapshot
        self.fn = "epilogue.mneme"

    def open(self):
        return self._snapshot


class FakeKernelDescr:
    def __init__(self, kernel_name="K", static_hash="H", prologue=None, epilogue=None):
        self.kernel_name = kernel_name
        self.static_hash = static_hash
        self.available_specializations = {"dummy": True}
        self.prologue = FakePrologueDescr(prologue or FakeSnapshot())
        self.epilogue = FakeEpilogueDescr(epilogue or FakeSnapshot())

    def open_states(self, buffer_size):
        return self.prologue.open(), self.epilogue.open()


class FakeModule:
    def __init__(self, name="m", clone_counter=None):
        self.name = name
        self._clone_counter = clone_counter if clone_counter is not None else {"n": 0}

    def clone(self):
        self._clone_counter["n"] += 1
        # clones share counter for observability
        return FakeModule(self.name + "_clone", self._clone_counter)


class FakeMemBuffer:
    def __init__(self, size=123):
        self._size = size

    def get_size(self):
        return self._size

class FakeMemStateRef:
    def __init__(self):
        pass

    def open(self):
        return self

    def __enter__(self):
        return self.open()

    def __eq__(self, other):
        return True

class FakeDeviceFunction:
    def __init__(self):
        self.profile_calls = []
        self.reg_usage = 17
        self.const_mem = 33
        self.local_mem = 44

    def profile(self, grid, block, pro_state, epi_state, shared_mem, iterations):
        self.profile_calls.append(
            (grid, block, pro_state, epi_state, shared_mem, iterations)
        )


class FakeDeviceModule:
    def __init__(self, device_func=None, kernel_name=None):
        self._device_func = device_func or FakeDeviceFunction()
        self._kernel_name = kernel_name

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def get_function(self, kernel_name):
        # could validate name here if you want
        return self._device_func


class FakeGpuKernelTimer:
    """Stands in for GpuKernelTimer: one fake measurement per launch."""

    def __init__(self, kernel_name, launches):
        self.kernel_name = kernel_name
        self.launches = launches
        self.measurements = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.measurements = list(range(self.launches))
        return False


class FakeRecordedExecution:
    def __init__(self, kernel_descr=None, kernel_instances=None):
        self.kernel_instances = (
            {"rid": kernel_descr} if kernel_instances is None else kernel_instances
        )
        self.link_calls = []

    @classmethod
    def from_json(cls, record_db):
        raise RuntimeError("You must monkeypatch from_json in tests")

    def __getitem__(self, record_id):
        return self.kernel_instances[record_id]

    def __iter__(self):
        return iter(self.kernel_instances)

    def __len__(self):
        return len(self.kernel_instances)

    def link_llvm_modules(self, prune=True, internalize=True):
        self.link_calls.append((prune, internalize))
        return FakeModule("linked")


def _reload_executor_module(monkeypatch):
    """
    tracing.traced decorators are applied at import time, so the module is
    reloaded after a test enables tracing. The profiler is stubbed because
    executors prepare their stage chain's process on construction.
    """
    mod = importlib.import_module(MODULE_PATH)
    mod = importlib.reload(mod)
    monkeypatch.setattr(replay_stages, "init_profiler", lambda: None, raising=True)
    monkeypatch.setattr(replay_stages, "GpuKernelTimer", FakeGpuKernelTimer, raising=True)
    monkeypatch.setattr(mod.jit, "register_pass_plugin", lambda path: None, raising=True)
    monkeypatch.setattr(mod.jit, "check_pass_plugin", lambda path: None, raising=True)
    return mod


def _patch_executor_init_dependencies(monkeypatch, mod, records):
    monkeypatch.setattr(
        mod.RecordedExecution,
        "from_json",
        staticmethod(lambda _: records),
        raising=True,
    )
    monkeypatch.setattr(mod, "set_device", lambda _: None, raising=True)
    monkeypatch.setattr(mod, "get_device_arch", lambda: "sm", raising=True)
    monkeypatch.setattr(mod, "get_device_count", lambda: 1, raising=True)


# --------------------------
# Tests
# --------------------------


def _capture_tracing(monkeypatch):
    from mneme import tracing

    events = []
    flushes = []

    class NativeTrace:
        def MnemePy_TraceTimestamp(self):
            return time.monotonic_ns()

        def MnemePy_TraceComplete(self, name, start, end, args):
            events.append({"name": name.decode(), "args": json.loads(args)})

        def MnemePy_TraceFlush(self):
            flushes.append(len(events))

        def MnemePy_TraceDisable(self, reason):
            raise AssertionError(reason.decode())

    monkeypatch.setattr(tracing, "enabled", True)
    monkeypatch.setattr(tracing, "_native", lambda: NativeTrace())
    return events, flushes


@pytest.mark.parametrize("verified", [False, True])
@pytest.mark.parametrize("record_db", ["db", Path("db")], ids=["string", "path"])
def test_trace_pipeline_covers_stages_and_preserves_execution(
    monkeypatch, verified, record_db
):
    """make sure tracing properly capturs the expected stages"""

    events, flushes = _capture_tracing(monkeypatch)
    mod = _reload_executor_module(monkeypatch)

    class Snapshot(FakeSnapshot):
        def __eq__(self, other):
            return verified

    kernel = FakeKernelDescr(prologue=Snapshot(), epilogue=Snapshot())
    _patch_executor_init_dependencies(monkeypatch, mod, FakeRecordedExecution(kernel))
    calls = []
    monkeypatch.setattr(
        mod.jit, "optimize", lambda _mod, _arch, passes, _cg: calls.append(passes)
    )

    def codegen(*args):
        calls.append("codegen")
        return FakeMemBuffer()

    monkeypatch.setattr(mod.jit, "codegen_object", codegen)
    function = FakeDeviceFunction()
    monkeypatch.setattr(
        replay_stages.DeviceModule, "from_MemBuffer",
        lambda _: FakeDeviceModule(device_func=function),
    )
    executor = mod.BaseExecutor(
        record_db=record_db,
        record_id="rid",
        stage_chain=replay_stages.default_stage_chain(iterations=3),
    )
    executor.link_ir()
    with executor:
        config = mod.ExperimentConfiguration()
        outcome = executor.execute(config, mod.parse_assembly(""))

    assert outcome.result.stages["verification"].result.verified is verified
    assert outcome.result.stages["timing"].status is StageStatus.COMPLETED
    assert calls == ["default<O3>", "codegen"]
    assert [call[-1] for call in function.profile_calls] == [1, 5]
    names = {event["name"] for event in events}
    assert {
        "metadata.load", "metadata.record", "snapshot.streaming.open",
        "verify.noop", "ir.link", "ir.clone",
        "ir.preprocess", "ir.purge_autoinit", "ir.optimize", "ir.codegen",
        "execution.verification",
        "execution.timing", "verify.compare", "snapshot.cleanup", "experiment",
    } <= names
    for name in ("metadata.load", "metadata.record"):
        metadata, = [event for event in events if event["name"] == name]
        assert metadata["args"]["record_database"] == str(record_db)
    experiment, = [e for e in events if e["name"] == "experiment"]
    assert experiment["args"]["config_hash"] == config.hash()
    assert experiment["args"]["configuration"] == config.to_dict()
    comparison, = [e for e in events if e["name"] == "verify.compare"]
    assert comparison["args"]["verified"] is verified
    timing, = [e for e in events if e["name"] == "execution.timing"]
    assert timing["args"] == {"iterations": 3, "warmup": 2}
    assert len(flushes) >= 5


def test_failed_stage_is_recorded_traced_and_cancels_later_stages(monkeypatch):
    """A stage that raises fails the experiment; the trace still flushes."""

    events, flushes = _capture_tracing(monkeypatch)
    mod = _reload_executor_module(monkeypatch)
    _patch_executor_init_dependencies(
        monkeypatch, mod, FakeRecordedExecution(FakeKernelDescr())
    )
    executor = mod.BaseExecutor(record_db="db", record_id="rid")
    executor.open()
    flushes.clear()

    def fail(*args, **kwargs):
        raise RuntimeError("build failed")

    monkeypatch.setattr(executor, "build", fail)
    outcome = executor.execute(mod.ExperimentConfiguration(), mod.parse_assembly(""))
    assert outcome.result.stages == {
        "verification": StageOutcome.failed(
            "verification", "build failed", {"record_build_stats": False}
        ),
        "timing": StageOutcome.cancelled(
            "timing", {"iterations": 3, "warmup": 2}
        ),
    }
    assert outcome.last_artifact is None
    assert isinstance(outcome.exception, RuntimeError)
    assert outcome.result.failed
    assert outcome.result.error is None
    stage, = [e for e in events if e["name"] == "execution.verification"]
    assert stage["args"]["error"] == "RuntimeError"
    assert "execution.timing" not in {e["name"] for e in events}
    assert flushes == [len(events)]
    executor.close()


def test_baseexecutor_init_sets_gpu_affinity_and_loads_records(monkeypatch):
    mod = _reload_executor_module(monkeypatch)

    calls = {"set_device": [], "get_arch": 0, "get_count": 0, "from_json": []}
    device_calls = []

    def fake_set_device(d):
        calls["set_device"].append(d)
        device_calls.append("set_device")

    monkeypatch.setattr(
        replay_stages, "init_profiler", lambda: device_calls.append("init_profiler")
    )

    def fake_get_arch():
        calls["get_arch"] += 1
        return "sm_80"

    def fake_get_count():
        calls["get_count"] += 1
        return 8

    kernel = FakeKernelDescr()
    rec = FakeRecordedExecution(kernel)

    def fake_from_json(path):
        calls["from_json"].append(path)
        return rec

    monkeypatch.setattr(mod, "set_device", fake_set_device, raising=True)
    monkeypatch.setattr(mod, "get_device_arch", fake_get_arch, raising=True)
    monkeypatch.setattr(mod, "get_device_count", fake_get_count, raising=True)
    monkeypatch.setattr(
        mod.RecordedExecution, "from_json", staticmethod(fake_from_json), raising=True
    )

    stage_chain = replay_stages.default_stage_chain(iterations=5)
    ex = mod.BaseExecutor(
        record_db="db.json", record_id="rid", device_id=3, stage_chain=stage_chain
    )

    assert ex.records is rec
    assert ex.record_id == "rid"
    assert ex.kernel_descr is kernel
    assert ex.device_arch == "sm_80"
    assert ex.num_devices == 8
    assert calls["set_device"] == [3]
    assert calls["from_json"] == ["db.json"]
    assert ex.stage_chain is stage_chain
    assert device_calls == ["init_profiler", "set_device"]


def test_baseexecutor_infers_single_record_id(monkeypatch):
    mod = _reload_executor_module(monkeypatch)

    kernel = FakeKernelDescr()
    rec = FakeRecordedExecution(kernel_instances={"only-rid": kernel})
    _patch_executor_init_dependencies(monkeypatch, mod, rec)

    ex = mod.BaseExecutor(record_db="db.json")

    assert ex.record_id == "only-rid"
    assert ex.kernel_descr is kernel


@pytest.mark.parametrize(
    ("record_ids", "expected_count"),
    [([], 0), (["first", "second"], 2)],
)
def test_baseexecutor_rejects_ambiguous_record_id(
    monkeypatch, record_ids, expected_count
):
    mod = _reload_executor_module(monkeypatch)

    kernel_instances = {record_id: FakeKernelDescr() for record_id in record_ids}
    rec = FakeRecordedExecution(kernel_instances=kernel_instances)
    monkeypatch.setattr(
        mod.RecordedExecution,
        "from_json",
        staticmethod(lambda _: rec),
        raising=True,
    )
    monkeypatch.setattr(
        mod,
        "get_device_arch",
        lambda: pytest.fail("GPU initialization should not be reached"),
        raising=True,
    )

    with pytest.raises(ValueError, match=f"found {expected_count}"):
        mod.BaseExecutor(record_db="db.json")


def test_baseexecutor_uses_explicit_record_id_with_multiple_instances(monkeypatch):
    mod = _reload_executor_module(monkeypatch)

    first = FakeKernelDescr(kernel_name="first")
    selected = FakeKernelDescr(kernel_name="selected")
    rec = FakeRecordedExecution(
        kernel_instances={"first-rid": first, "selected-rid": selected}
    )
    _patch_executor_init_dependencies(monkeypatch, mod, rec)

    ex = mod.BaseExecutor(record_db="db.json", record_id="selected-rid")

    assert ex.record_id == "selected-rid"
    assert ex.kernel_descr is selected


@pytest.mark.parametrize("noop_verifies", [False, True])
def test_open_close_context_manager_opens_and_closes_resources(
    monkeypatch, noop_verifies
):
    mod = _reload_executor_module(monkeypatch)

    kernel = FakeKernelDescr(
        prologue=FakeSnapshot(state="P", noop_verifies=noop_verifies),
        epilogue=FakeSnapshot(state="E"),
    )
    rec = FakeRecordedExecution(kernel)

    monkeypatch.setattr(
        mod.RecordedExecution, "from_json", staticmethod(lambda _: rec), raising=True
    )
    monkeypatch.setattr(mod, "set_device", lambda _: None, raising=True)
    monkeypatch.setattr(mod, "get_device_arch", lambda: "sm", raising=True)
    monkeypatch.setattr(mod, "get_device_count", lambda: 1, raising=True)

    ex = mod.BaseExecutor(record_db="x", record_id="rid", device_id=0)

    with ex as opened:
        assert opened.prologue._state == "P"
        assert opened.epilogue._state == "E"
        assert opened.noop_verifies is noop_verifies

    # After context exit
    assert ex._prologue is None
    assert ex._epilogue is None


def test_link_ir_forwards_prune_and_internalize(monkeypatch):
    mod = _reload_executor_module(monkeypatch)

    kernel = FakeKernelDescr()
    rec = FakeRecordedExecution(kernel)

    monkeypatch.setattr(
        mod.RecordedExecution, "from_json", staticmethod(lambda _: rec), raising=True
    )
    monkeypatch.setattr(mod, "set_device", lambda _: None, raising=True)
    monkeypatch.setattr(mod, "get_device_arch", lambda: "sm", raising=True)
    monkeypatch.setattr(mod, "get_device_count", lambda: 1, raising=True)

    ex = mod.BaseExecutor(record_db="x", record_id="rid")

    m = ex.link_ir()
    assert isinstance(m, FakeModule)
    assert rec.link_calls == [(True, True)]


@pytest.mark.parametrize(
    ("ir_input", "file_mode", "file_contents", "expected_parser", "expected_data"),
    [
        (
            "define void @K() { ret void }",
            None,
            None,
            "asm",
            "define void @K() { ret void }",
        ),
        (
            "kernel.ll",
            "w",
            "define void @K() { ret void }",
            "asm",
            "define void @K() { ret void }",
        ),
        ("kernel.bc", "wb", b"bitcode", "bitcode", b"bitcode"),
    ],
)
def test_set_new_ir_parses_and_prunes_replacement_ir(
    monkeypatch,
    tmp_path,
    ir_input,
    file_mode,
    file_contents,
    expected_parser,
    expected_data,
):
    mod = _reload_executor_module(monkeypatch)

    kernel = FakeKernelDescr(kernel_name="K")
    rec = FakeRecordedExecution(kernel)

    monkeypatch.setattr(
        mod.RecordedExecution, "from_json", staticmethod(lambda _: rec), raising=True
    )
    monkeypatch.setattr(mod, "set_device", lambda _: None, raising=True)
    monkeypatch.setattr(mod, "get_device_arch", lambda: "sm", raising=True)
    monkeypatch.setattr(mod, "get_device_count", lambda: 1, raising=True)

    parsed_module = FakeModule("parsed")
    calls = []

    def fake_parse_assembly(data):
        calls.append(("asm", data))
        return parsed_module

    def fake_parse_bitcode(data):
        calls.append(("bitcode", data))
        return parsed_module

    def fake_internalize(ir, kernel_name):
        calls.append(("internalize", ir, kernel_name))

    def fake_prune(ir):
        calls.append(("prune", ir))

    monkeypatch.setattr(mod, "parse_assembly", fake_parse_assembly, raising=True)
    monkeypatch.setattr(mod, "parse_bitcode", fake_parse_bitcode, raising=True)
    monkeypatch.setattr(mod.jit, "internalize", fake_internalize, raising=True)
    monkeypatch.setattr(mod.jit, "pruneIR", fake_prune, raising=True)

    if file_mode is not None:
        ir_path = tmp_path / ir_input
        with open(ir_path, file_mode) as f:
            f.write(file_contents)
        ir_input = str(ir_path)

    ex = mod.BaseExecutor(record_db="x", record_id="rid")

    assert ex.set_new_ir(ir_input) is parsed_module
    assert calls == [
        (expected_parser, expected_data),
        ("internalize", parsed_module, "K"),
        ("prune", parsed_module),
    ]


def test_preprocess_ir_calls_jit_hooks_based_on_config(monkeypatch):
    mod = _reload_executor_module(monkeypatch)

    # Setup executor with prologue/epilogue loaded
    pro = FakeSnapshot(state="P", args=[1, 2], num_args=2)
    epi = FakeSnapshot(state="E")
    kernel = FakeKernelDescr(static_hash="H0", prologue=pro, epilogue=epi)
    rec = FakeRecordedExecution(kernel)

    monkeypatch.setattr(
        mod.RecordedExecution, "from_json", staticmethod(lambda _: rec), raising=True
    )
    monkeypatch.setattr(mod, "set_device", lambda _: None, raising=True)
    monkeypatch.setattr(mod, "get_device_arch", lambda: "sm", raising=True)
    monkeypatch.setattr(mod, "get_device_count", lambda: 1, raising=True)

    calls = []

    def spec_args(ir, code_hash, kname, args, num_args, avail):
        calls.append(("args", code_hash, kname, tuple(args), num_args))
        return code_hash + "|A"

    def spec_dims(ir, code_hash, kname, grid, block):
        calls.append(("dims", code_hash, kname))
        return code_hash + "|D"

    def set_lb(ir, code_hash, kname, max_thr, min_b):
        calls.append(("lb", code_hash, kname, max_thr, min_b))
        return code_hash + "|L"

    monkeypatch.setattr(mod.jit, "specialize_args", spec_args, raising=True)
    monkeypatch.setattr(mod.jit, "specialize_dims", spec_dims, raising=True)
    monkeypatch.setattr(mod.jit, "set_launch_bounds", set_lb, raising=True)

    ex = mod.BaseExecutor(record_db="x", record_id="rid")
    ex.open()

    cfg = mod.ExperimentConfiguration(
        specialize=True,
        specialize_dims=True,
        set_launch_bounds=True,
        max_threads=256,
        min_blocks_per_sm=2,
    )
    ir = FakeModule("root")

    code_hash, out_ir = ex._preprocess_ir(cfg, ir)
    assert out_ir is ir
    assert code_hash == "H0|A|D|L"
    assert [c[0] for c in calls] == ["args", "dims", "lb"]

    ex.close()


@pytest.mark.parametrize("purge_autoinit", [False, True])
def test_prepare_and_build_measure_stages_and_obj_size(monkeypatch, purge_autoinit):
    mod = _reload_executor_module(monkeypatch)
    _patch_executor_init_dependencies(
        monkeypatch, mod, FakeRecordedExecution(FakeKernelDescr())
    )
    ex = mod.BaseExecutor(record_db="x", record_id="rid")

    spy = {"pre": 0, "opt": 0, "cg": 0}

    def fake_pre(cfg, ir):
        spy["pre"] += 1
        return "H", ir

    def fake_opt(cfg, ir):
        spy["opt"] += 1

    def fake_cg(cfg, ir):
        spy["cg"] += 1
        return FakeMemBuffer(size=999)

    monkeypatch.setattr(ex, "_preprocess_ir", fake_pre, raising=True)
    monkeypatch.setattr(ex, "_optimize", fake_opt, raising=True)
    monkeypatch.setattr(ex, "_codegen", fake_cg, raising=True)
    purge_clock = [3.5, 4.0] if purge_autoinit else []
    clock = [1.0, 3.0, *purge_clock, 6.0, 10.0, 15.0]
    monkeypatch.setattr(mod.time, "perf_counter", iter(clock).__next__)

    cfg = mod.ExperimentConfiguration()
    ir = mod.parse_assembly("")

    prepared = ex.prepare_ir(cfg, ir, purge_autoinit=purge_autoinit)
    artifact = ex.build(cfg, prepared)
    assert prepared.ir_module is not ir
    assert prepared.purge_changed is False
    assert artifact.ir_module is prepared.ir_module
    assert isinstance(artifact.object, FakeMemBuffer)
    # The purge time counts toward opt_time.
    assert artifact.stats == BuildStats(
        preprocess_ir_time=2.0,
        opt_time=4.5 if purge_autoinit else 4.0,
        codegen_time=5.0,
        obj_size=999,
    )
    assert spy == {"pre": 1, "opt": 1, "cg": 1}


@pytest.mark.parametrize("timing_first", [False, True])
@pytest.mark.parametrize("purge_changed", [False, True])
def test_build_reuse_in_either_order(timing_first, purge_changed):
    preparations = []
    builds = []

    def prepare_ir(config, root_ir, purge_autoinit):
        preparations.append(purge_autoinit)
        return replay_stages.PreparedIR(
            root_ir.clone(), 0.0, purge_changed=purge_autoinit and purge_changed
        )

    def build(config, prepared):
        builds.append(prepared)
        return BuildArtifact(prepared.ir_module, FakeMemBuffer(), BuildStats())

    executor = types.SimpleNamespace(prepare_ir=prepare_ir, build=build)
    experiment = replay_stages.ReplayExperiment(
        executor, replay_stages.ExperimentConfiguration(), FakeModule()
    )
    first = replay_stages.BuildVariant(purge_autoinit=timing_first)
    second = replay_stages.BuildVariant(purge_autoinit=not timing_first)

    a = experiment.build(first)
    assert builds[0].purge_changed == (purge_changed and timing_first)
    assert len(builds) == 1
    b = experiment.build(second)
    if purge_changed:
        assert a is not b
        assert builds[1].purge_changed == (not timing_first)
    else:
        assert a is b
    assert experiment.build(first) is a
    assert experiment.most_recent_artifact is a
    assert experiment.build(second) is b
    assert preparations == ([True, False] if purge_changed else [True])
    assert len(builds) == (2 if purge_changed else 1)


@pytest.mark.parametrize("record_build_stats", [False, True])
def test_stages_record_resource_usage_and_noop_verifies(monkeypatch, record_build_stats):
    mod = _reload_executor_module(monkeypatch)
    _patch_executor_init_dependencies(
        monkeypatch, mod, FakeRecordedExecution(FakeKernelDescr(kernel_name="K"))
    )

    class Snapshot(FakeSnapshot):
        def __eq__(self, other):
            return True

    ex = mod.BaseExecutor(record_db="x", record_id="rid")
    ex._prologue = Snapshot(state="P")
    ex._epilogue = Snapshot(state="E")
    ex.noop_verifies = True

    device_func = FakeDeviceFunction()
    monkeypatch.setattr(
        replay_stages.DeviceModule,
        "from_MemBuffer",
        staticmethod(lambda mb: FakeDeviceModule(device_func=device_func)),
        raising=True,
    )

    prepared_purges = []
    built = []

    def fake_prepare_ir(cfg, root_ir, purge_autoinit):
        prepared_purges.append(purge_autoinit)
        return replay_stages.PreparedIR(
            root_ir.clone(), 0.0, purge_changed=purge_autoinit
        )

    def fake_build(cfg, prepared):
        built.append(prepared)
        return BuildArtifact(prepared.ir_module, FakeMemBuffer(), BuildStats(obj_size=999))

    monkeypatch.setattr(ex, "prepare_ir", fake_prepare_ir, raising=True)
    monkeypatch.setattr(ex, "build", fake_build, raising=True)
    experiment = replay_stages.ReplayExperiment(
        ex, mod.ExperimentConfiguration(), FakeModule()
    )

    verification = VerificationStage(record_build_stats=record_build_stats).execute(
        experiment
    )
    assert TimingStage(iterations=1, warmup=0).execute(experiment).exec_time == [0]
    timing = TimingStage(iterations=5, warmup=2).execute(experiment)

    # The purge changed the IR, so each variant is built once per experiment;
    # the second timing stage reuses the purged build.
    assert prepared_purges == [True, False]
    assert len(built) == 2
    assert [call[2:4] for call in device_func.profile_calls] == [("P", "E")] * 3
    assert [call[-1] for call in device_func.profile_calls] == [1, 1, 7]
    assert verification.verified is True
    assert verification.noop_verifies is True
    expected_build = BuildStats(obj_size=999) if record_build_stats else None
    assert verification.build == expected_build
    assert timing.exec_time == list(range(2, 7))
    assert timing.build.obj_size == 999
    assert timing.reg_usage == device_func.reg_usage
    assert timing.const_mem_usage == device_func.const_mem
    assert timing.local_mem_usage == device_func.local_mem


@pytest.mark.parametrize(
    "has_auto_init, verified, short_circuit",
    [
        pytest.param(False, True, False, id="shared-build"),
        pytest.param(True, True, True, id="separate-builds"),
        pytest.param(True, False, True, id="skip-timing-after-failure"),
        pytest.param(False, False, False, id="time-after-failure"),
    ],
)
@pytest.mark.parametrize("kernel_timing", [True, False])
def test_execute_orchestrates_verification_and_timing_stages(
    monkeypatch, has_auto_init, verified, short_circuit, kernel_timing
):
    mod = _reload_executor_module(monkeypatch)
    if not kernel_timing:
        def unexpected_profiler(*args):
            pytest.fail("Untimed replay must not initialize or use the internal profiler")

        monkeypatch.setattr(replay_stages, "init_profiler", unexpected_profiler)
        monkeypatch.setattr(replay_stages, "GpuKernelTimer", unexpected_profiler)

    class Snapshot(FakeSnapshot):
        def __eq__(self, other):
            return verified

    shared_snap = Snapshot(state="S")
    kernel = FakeKernelDescr(prologue=shared_snap, epilogue=shared_snap)
    _patch_executor_init_dependencies(monkeypatch, mod, FakeRecordedExecution(kernel))

    # Exercise the native purge on the same annotated IR as the LLVM pass test.
    fixture = Path(__file__).resolve().parents[2] / "tests/pass/purge-autoinit.ll"
    ir = mod.parse_assembly(fixture.read_text())
    if not has_auto_init:
        assert ir.purge_auto_init()

    builds = []

    def codegen(module, arch, opt_level):
        buffer = FakeMemBuffer()
        builds.append((module, buffer))
        return buffer

    device_func = FakeDeviceFunction()
    loaded = []

    def load(buffer):
        loaded.append(buffer)
        return FakeDeviceModule(device_func=device_func)

    monkeypatch.setattr(mod.jit, "optimize", lambda *args: None)
    monkeypatch.setattr(mod.jit, "codegen_object", codegen)
    monkeypatch.setattr(replay_stages.DeviceModule, "from_MemBuffer", staticmethod(load))

    with mod.BaseExecutor(
        record_db="x",
        record_id="rid",
        device_id=3,
        stage_chain=replay_stages.default_stage_chain(
            iterations=3, short_circuit=short_circuit, kernel_timing=kernel_timing
        ),
    ) as executor:
        outcome = executor.execute(mod.ExperimentConfiguration(), ir)

    assert outcome.result.gpu_id == 3
    assert list(outcome.result.stages) == ["verification", "timing" if kernel_timing else "launch"]
    stage_kind = "timing" if kernel_timing else "launch"
    stage_config = {"iterations": 3, "warmup": 2} if kernel_timing else {"launches": 5}
    timed = verified or not short_circuit
    assert outcome.result.chain_config == {"short_circuit": short_circuit}
    assert outcome.result.stages["verification"].config == {"record_build_stats": False}
    assert outcome.result.stages["verification"].result.verified is verified
    assert (outcome.result.stages[stage_kind].status is StageStatus.COMPLETED) is timed
    if not timed:
        assert outcome.result.stages[stage_kind] == StageOutcome.cancelled(
            stage_kind, stage_config
        )
    else:
        assert outcome.result.stages[stage_kind].config == stage_config
        timing = outcome.result.stages[stage_kind].result
        if kernel_timing:
            assert timing.exec_time == [2, 3, 4]
        else:
            assert type(timing) is LaunchResult
            assert "exec_time" not in timing.to_dict()
        assert timing.reg_usage == device_func.reg_usage
    assert len(builds) == (2 if has_auto_init and timed else 1)

    verification_ir, verification_buffer = builds[0]
    assert ('!"auto-init"' in str(verification_ir)) is has_auto_init
    expected_loads = [verification_buffer]
    expected_launches = [1]
    if timed:
        timing_ir, timing_buffer = builds[-1]
        assert '!"auto-init"' not in str(timing_ir)
        assert outcome.result.stages[stage_kind].result.build.obj_size == timing_buffer.get_size()
        expected_loads.append(timing_buffer)
        expected_launches.append(5)
    assert loaded == expected_loads
    assert [call[-1] for call in device_func.profile_calls] == expected_launches
    assert outcome.last_artifact.ir_module is builds[-1][0]
    assert outcome.last_artifact.ir_module is not ir


@pytest.mark.parametrize("factory", [TimingStage, replay_stages.default_stage_chain])
@pytest.mark.parametrize(
    "iterations, warmup, message",
    [(0, 0, "iterations"), (-1, 2, "iterations"), (3, -1, "warmup")],
)
def test_invalid_timing_counts_are_rejected_at_construction(factory, iterations, warmup, message):
    with pytest.raises(ValueError, match=message):
        factory(iterations=iterations, warmup=warmup)


@pytest.mark.parametrize(
    "stages, message",
    [
        ((), "at least one stage"),
        ((TimingStage(), VerificationStage(), TimingStage(warmup=0)), "repeated: timing"),
    ],
    ids=["empty", "repeated-kind"],
)
def test_stage_chain_rejects_empty_or_repeated_kinds(stages, message):
    with pytest.raises(ValueError, match=message):
        replay_stages.StageChain(stages)


def test_stage_chain_rejects_mismatched_result_kind():
    @dataclass(frozen=True)
    class BrokenStage(replay_stages.ReplayStage):
        kind = "custom"

        def execute(self, experiment):
            return TimingResult()

    experiment = types.SimpleNamespace(
        executor=types.SimpleNamespace(record_id="rid", device_id=0),
        config={},
        most_recent_artifact=None,
    )
    chain = replay_stages.StageChain((BrokenStage(), TimingStage()))
    outcome = chain.execute(experiment)

    assert isinstance(outcome.exception, ValueError)
    assert outcome.result.stages["custom"].status is StageStatus.FAILED
    assert "returned a result of kind 'timing'" in outcome.result.failure_message
    assert outcome.result.stages["timing"].status is StageStatus.CANCELLED


def test_executor_registers_pass_plugins_after_its_own(monkeypatch, tmp_path):
    mod = _reload_executor_module(monkeypatch)
    _patch_executor_init_dependencies(
        monkeypatch, mod, FakeRecordedExecution(FakeKernelDescr())
    )
    registered = []
    monkeypatch.setattr(mod.jit, "register_pass_plugin", registered.append)
    library = tmp_path / "libMyPass.so"
    library.touch()

    mod.BaseExecutor(record_db="x", record_id="rid", pass_plugins=[str(library)])

    assert registered == [mod.MNEME_PASS_PLUGIN_LIB, str(library)]


def test_executor_rejects_missing_pass_plugin(monkeypatch, tmp_path):
    mod = _reload_executor_module(monkeypatch)
    _patch_executor_init_dependencies(
        monkeypatch, mod, FakeRecordedExecution(FakeKernelDescr())
    )
    missing = tmp_path / "libMissing.so"

    with pytest.raises(ValueError, match=f"Pass plugin library not found: {missing}"):
        mod.BaseExecutor(record_db="x", record_id="rid", pass_plugins=[str(missing)])


@pytest.mark.parametrize(
    "make_error, status, needs_fresh_process",
    [
        (
            lambda jit: jit.InvalidPassPipelineError(
                "Invalid LLVM pass pipeline 'defualt<O3>': unknown pass name 'defualt<O3>'"
            ),
            "compile_error",
            False,
        ),
        (lambda jit: RuntimeError("unknown pass name 'defualt<O3>'"), "runtime_error", True),
    ],
    ids=["invalid-pipeline", "other-error"],
)
def test_tuneworker_process_payload_reports_failed_stage(
    monkeypatch, make_error, status, needs_fresh_process
):
    classify_result = pytest.importorskip(
        "mneme.tuning.session",
        reason="tune tests need optuna",
    ).classify_result
    mod = _reload_executor_module(monkeypatch)

    kernel = FakeKernelDescr()
    rec = FakeRecordedExecution(kernel)

    monkeypatch.setattr(
        mod.RecordedExecution, "from_json", staticmethod(lambda _: rec), raising=True
    )
    monkeypatch.setattr(mod, "set_device", lambda _: None, raising=True)
    monkeypatch.setattr(mod, "get_device_arch", lambda: "sm", raising=True)
    monkeypatch.setattr(mod, "get_device_count", lambda: 1, raising=True)

    worker = mod.TuneWorker(record_db="x", record_id="rid", device_id=2)

    def fake_optimize(*args):
        raise make_error(mod.jit)

    monkeypatch.setattr(mod.jit, "optimize", fake_optimize, raising=True)

    with worker:
        res = worker.process_payload(
            mod.parse_assembly(""), mod.ExperimentConfiguration()
        )

    assert res.gpu_id == 2
    assert res.failed is True
    assert res.error is None
    assert "unknown pass name 'defualt<O3>'" in res.stages["verification"].error
    assert res.stages["timing"].status is StageStatus.CANCELLED
    assert classify_result(res) == status
    assert worker.needs_fresh_process is needs_fresh_process


@pytest.mark.parametrize("needs_fresh_process", [False, True], ids=["reused", "exits"])
@pytest.mark.parametrize("short_circuit", [False, True])
def test_tuneworker_run_process_and_terminate(
    monkeypatch, tmp_path, short_circuit, needs_fresh_process
):
    events, flushes = _capture_tracing(monkeypatch)
    mod = _reload_executor_module(monkeypatch)

    # Save the real staticmethod BEFORE monkeypatching the class name.
    real_run = mod.TuneWorker.run

    # Patch os redirections to avoid touching real fd 1/2
    monkeypatch.setattr(mod.os, "open", lambda *a, **k: 999, raising=True)
    monkeypatch.setattr(mod.os, "dup2", lambda *a, **k: None, raising=True)

    set_ir_calls = []
    process_ir_names = []
    worker_options = []
    pass_plugins = ["/path/libMyPass.so"]

    class FakeWorker:
        def __init__(self, record_db, record_id, device_id, stage_chain, pass_plugins,
                     buffer_size):
            self.record_db = record_db
            self.record_id = record_id
            self.device_id = device_id
            self.needs_fresh_process = needs_fresh_process
            worker_options.append((stage_chain, pass_plugins))

        def link_ir(self):
            return FakeModule("root_ir")

        def set_new_ir(self, ir_data):
            set_ir_calls.append(ir_data)
            return FakeModule("replacement_ir")

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def process_payload(self, ir_module, config):
            process_ir_names.append(ir_module.name)
            return mod.ExperimentResult(
                stages={"verification": StageOutcome.completed(VerificationResult(verified=True))}
            )

    # Replace TuneWorker constructor used inside run()
    monkeypatch.setattr(
        mod, "TuneWorker", lambda *a, **k: FakeWorker(*a, **k), raising=True
    )

    req_q = queue.Queue()
    resp_q = queue.Queue()

    class FakeEvent:
        def __init__(self):
            self.set_called = 0

        def set(self):
            self.set_called += 1

    state = FakeEvent()

    req_q.put({"payload": "set_ir", "data": "replacement asm"})
    req_q.put(
        {
            "payload": "process",
            "exp_id": 7,
            "data": mod.ExperimentConfiguration().to_dict(),
        }
    )
    req_q.put({"payload": "process", "exp_id": 8, "data": {"grid": {}, "block": {}}})
    req_q.put({"payload": "terminate"})

    stage_chain = replay_stages.default_stage_chain(iterations=3, short_circuit=short_circuit)

    # Call the saved real staticmethod
    real_run(
        request_q=req_q,
        response_q=resp_q,
        record_db="db.json",
        record_id="rid",
        device_id=0,
        results_db_dir=str(tmp_path),
        state=state,
        stage_chain=stage_chain,
        pass_plugins=pass_plugins,
    )

    assert worker_options == [(stage_chain, pass_plugins)]
    assert state.set_called == 1
    assert set_ir_calls == ["replacement asm"]
    msg = resp_q.get_nowait()
    assert msg["payload"] == "result"
    assert msg["exp_id"] == 7
    assert isinstance(msg["data"], dict)
    assert msg["llvm_ir"] == ""
    requests = [e["args"]["request_id"] for e in events if e["name"] == "tuning.request"]
    if needs_fresh_process:
        assert process_ir_names == ["replacement_ir_clone"]
        assert requests == [7]
        assert resp_q.empty()
    else:
        assert process_ir_names == ["replacement_ir_clone"] * 2
        assert requests == [7, 8]
        assert resp_q.get_nowait()["exp_id"] == 8
    assert len(flushes) >= 2


def test_tuneworker_run_logs_failed_set_ir(monkeypatch, tmp_path):
    mod = _reload_executor_module(monkeypatch)

    real_run = mod.TuneWorker.run

    monkeypatch.setattr(mod.os, "open", lambda *a, **k: 999, raising=True)
    monkeypatch.setattr(mod.os, "dup2", lambda *a, **k: None, raising=True)

    errors = []
    monkeypatch.setattr(
        mod.logger, "error", lambda msg: errors.append(msg), raising=True
    )

    class FakeWorker:
        def __init__(self, record_db, record_id, device_id, stage_chain, pass_plugins,
                     buffer_size):
            self.device_id = device_id

        def link_ir(self):
            return FakeModule("root_ir")

        def set_new_ir(self, ir_data):
            return None

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(
        mod, "TuneWorker", lambda *a, **k: FakeWorker(*a, **k), raising=True
    )

    req_q = queue.Queue()
    resp_q = queue.Queue()

    class FakeEvent:
        def __init__(self):
            self.set_called = 0

        def set(self):
            self.set_called += 1

    state = FakeEvent()

    req_q.put({"payload": "set_ir", "data": "bad asm"})
    req_q.put({"payload": "terminate"})

    real_run(
        request_q=req_q,
        response_q=resp_q,
        record_db="db.json",
        record_id="rid",
        device_id=3,
        results_db_dir=str(tmp_path),
        state=state,
        stage_chain=replay_stages.default_stage_chain(),
    )

    assert state.set_called == 1
    assert errors == ["Worker 3 failed to set new IR"]
    assert resp_q.empty()


def test_launch_result_live_memory(monkeypatch):
    import ctypes as ct

    import numpy as np

    from mneme.llvm import ffi

    executor = types.SimpleNamespace(
        kernel_descr=types.SimpleNamespace(kernel_name="K"),
        prologue=FakeSnapshot(state="P"),
        epilogue=FakeSnapshot(state="E"),
    )
    monkeypatch.setattr(
        replay_stages.DeviceModule, "from_MemBuffer", lambda mb: FakeDeviceModule()
    )
    experiment = replay_stages.ReplayExperiment(
        executor, replay_stages.ExperimentConfiguration(), FakeModule()
    )
    artifact = BuildArtifact(FakeModule(), FakeMemBuffer(), BuildStats())
    name = ct.create_string_buffer(b"flux")
    shape = (ct.c_uint64 * 2)(2, 3)
    device = np.arange(6, dtype=np.float32).reshape(2, 3)

    def describe(state, views, count):
        assert state == "P"
        if count:
            view = views[0]
            view.name, view.name_size = ct.addressof(name), 4
            view.shape, view.rank = shape, 2
            view.address, view.offset, view.dtype = 0x1008, 8, b"float32"
        return 1

    def copy(state, base, offset, dest, size):
        assert (state, base, offset, size) == ("P", 0x1000, 8, device.nbytes)
        ct.memmove(dest, device.ctypes.data, size)
        return True

    monkeypatch.setitem(ffi.lib._fntab, "MnemePy_replayArrays", describe)
    monkeypatch.setitem(ffi.lib._fntab, "MnemePy_copyReplayArray", copy)
    with experiment.load(artifact) as kernel:
        with pytest.raises(ValueError):
            kernel.launch(0)
        result = kernel.launch(1)
        assert list(result.memory) == ["flux"]
        with pytest.raises(KeyError):
            result.memory["missing"]
        first = result.memory["flux"]
        assert first.dtype == device.dtype
        assert not first.flags.writeable
        latest = kernel.launch(1)
        device.fill(7)
        np.testing.assert_array_equal(result.memory["flux"], device)
        np.testing.assert_array_equal(latest.memory["flux"], device)
        unread = kernel.launch(1)

    np.testing.assert_array_equal(result.memory["flux"], device)
    executor.prologue._state = None
    with pytest.raises(RuntimeError, match="closed"):
        result.memory["flux"]
    with pytest.raises(RuntimeError, match="closed"):
        unread.memory["flux"]
    np.testing.assert_array_equal(first, np.arange(6).reshape(2, 3))
