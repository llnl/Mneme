import copy
import hashlib
import json
from ctypes import Structure, c_uint
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any, ClassVar, Dict, List, Mapping, Optional


def _to_serializable(obj: Any) -> Any:
    """
    Turn arbitrary config objects into something JSON-serializable and
    deterministically ordered, so hashing is stable across runs.
    """
    # Special case: your dim3
    if isinstance(obj, dim3):
        return obj.to_dict()

    # Nested dataclasses
    if is_dataclass(obj):
        result = {}
        for f in fields(obj):
            value = getattr(obj, f.name)
            result[f.name] = _to_serializable(value)
        return result

    # Containers
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]

    if isinstance(obj, dict):
        # Sort keys to make it deterministic
        return {k: _to_serializable(obj[k]) for k in sorted(obj.keys())}

    # Everything else: ints, floats, bools, strings, None...
    return obj


class dim3(Structure):
    _fields_ = [("x", c_uint), ("y", c_uint), ("z", c_uint)]

    def __init__(self, x=1, y=1, z=1):
        super().__init__(x, y, z)

    def __repr__(self):
        return f"dim3({self.x}, {self.y}, {self.z})"

    def to_dict(self):
        return {"x": int(self.x), "y": int(self.y), "z": int(self.z)}

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


@dataclass
class ExperimentConfiguration:
    """
    Configuration for a single Mneme record/replay experiment.

    This object captures all knobs that control kernel launch configuration,
    specialization strategy, and code generation behavior. It is intended to be
    hashable (via :meth:`hash`) so the same configuration can be given a stable,
    persistent identifier across runs.

    Attributes
    ----------
    grid : dim3
        Grid dimensions (x, y, z) of the kernel launch.
    block : dim3
        Block dimensions (x, y, z) of the kernel launch.
    shared_mem : int
        Amount of dynamic shared memory to allocate for the launch.
    specialize : bool
        Whether to enable specialization based on the recorded execution
        (e.g., specializing on input sizes or recorded parameters).
    set_launch_bounds : bool
        Whether to explicitly set CUDA launch bounds for the generated kernel.
    max_threads : int
        Maximum number of threads per block to assume when setting launch bounds
        or during specialization.
    min_blocks_per_sm : int
        Minimum number of resident blocks per SM when computing launch bounds.
    specialize_dims : bool
        Whether to specialize based on the recorded grid/block dimensions.
    passes : str
        Optimization pass pipeline specification, e.g. ``"default<O3>"``.
    codegen_opt : int
        Code generation optimization level (e.g., 0–3).
    prune : bool
        Whether to enable IR pruning / dead-code elimination in the generated
        kernel. This is mandatory always true. We will explore later the impact of it.
    internalize : bool
        Whether to internalize symbols (e.g., limit symbol visibility) during
        code generation. This is mandatory always true. We will explore later the impact of it.
    """

    grid: dim3 = field(default_factory=dim3)
    block: dim3 = field(default_factory=dim3)
    shared_mem: int = 0
    specialize: bool = False
    set_launch_bounds: bool = False
    max_threads: int = 1024
    min_blocks_per_sm: int = 1
    specialize_dims: bool = False
    passes: str = "default<O3>"
    codegen_opt: int = 3
    prune: bool = True
    internalize: bool = True

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentConfiguration":
        """
        Construct a configuration from a plain dictionary.

        The dictionary is expected to contain JSON-/YAML-serializable
        representations, with ``"grid"`` and ``"block"`` encoded as dictionaries
        compatible with :meth:`dim3.from_dict`.

        Parameters
        ----------
        data : dict
            Dictionary containing configuration fields.

        Returns
        -------
        ExperimentConfiguration
            A new configuration instance initialized from ``data``.
        """
        data = dict(data)

        grid = data.pop("grid")
        block = data.pop("block")

        if isinstance(grid, dim3):
            grid_obj = grid
        else:
            grid_obj = dim3.from_dict(grid)

        if isinstance(block, dim3):
            block_obj = block
        else:
            block_obj = dim3.from_dict(block)

        return cls(grid=grid_obj, block=block_obj, **data)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the configuration to a plain dictionary.

        Returns
        -------
        dict
            A JSON-/YAML-serializable dictionary representation of the
            configuration, suitable for persistence or hashing.
        """

        return _to_serializable(self)

    def is_valid(self):
        """
        Checks if the configuration follows device constraints

        Returns
        -------
        bool
            A boolean value indicating whether this is a valid configuration
        """
        if self.set_launch_bounds and (
            self.max_threads < (self.block.x * self.block.y * self.block.z)
        ):
            return False
        return True

    def ground(self):
        """
        Values that are 'unused' are set on default values. This can help when hashing configs

        Returns
        -------
            None
                This function does not return anyhing, but modifies the contents of the class in place
        """

        if not self.set_launch_bounds:
            self.max_threads = 0
            self.min_blocks_per_sm = 0

    def hash(self) -> str:
        """
        Compute a stable SHA-256 hash of the full configuration.

        The hash is computed from a normalized, JSON-serializable view of the
        configuration so that identical configurations produce the same digest
        across processes and runs.

        Returns
        -------
        str
            Hex-encoded SHA-256 digest of the configuration.
        """
        serializable = _to_serializable(self)
        # sort_keys + compact separators => deterministic string
        payload = json.dumps(serializable, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class BuildStats:
    """
    Measurements of one build of the replayed kernel.

    Attributes
    ----------
    preprocess_ir_time : float
        Time spent in applying ``proteus`` specific optimizations.
    opt_time : float
        Time spent removing auto-init, when the build does, and optimizing.
    codegen_time : float
        Time spent in the code generation / compilation phase.
    obj_size : int
        Size of the generated object.
    """

    preprocess_ir_time: float = 0.0
    opt_time: float = 0.0
    codegen_time: float = 0.0
    obj_size: int = 0


_STAGE_RESULT_TYPES: Dict[str, type] = {}


@dataclass
class StageResult:
    """
    Measurements owned by a single stage.

    Register each dataclass under its stage kind with :func:`register_stage_result`
    so a worker's serialized measurements can be restored to their original type.
    A stage that reports build measurements uses a ``build`` field of type
    ``BuildStats`` or ``Optional[BuildStats]``.
    """

    kind: ClassVar[str]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the measurements, omitting unrecorded build stats."""
        data = asdict(self)
        if data.get("build") is None:
            data.pop("build", None)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StageResult":
        """Build a result from :meth:`to_dict` output; absent fields keep their defaults."""
        own = dict(data)
        unknown = sorted(set(own) - {f.name for f in fields(cls)})
        if unknown:
            raise TypeError(
                f"Unknown fields of the {cls.kind!r} stage result: {', '.join(unknown)}"
            )
        if own.get("build") is not None:
            own["build"] = BuildStats(**own["build"])
        return cls(**own)


def register_stage_result(cls):
    """
    Register the result dataclass used to deserialize a completed stage.

    Apply above ``@dataclass``. Each stage kind must be unique.
    """
    if cls.kind in _STAGE_RESULT_TYPES:
        raise TypeError(f"Stage result kind {cls.kind!r} is already registered")
    _STAGE_RESULT_TYPES[cls.kind] = cls
    return cls


@register_stage_result
@dataclass
class VerificationResult(StageResult):
    """
    Result of a verification stage.

    Attributes
    ----------
    verified : bool
        Whether the replay matched the results of the recorded execution.
    noop_verifies : bool
        Whether the recorded input alone matches the recorded output, meaning a
        kernel that does nothing would also verify.
    build : BuildStats or None
        Measurements of the verification build, set only when the stage was
        constructed with ``VerificationStage(record_build_stats=True)``.
    """

    kind: ClassVar[str] = "verification"
    verified: bool = False
    noop_verifies: bool = False
    build: Optional[BuildStats] = None


@register_stage_result
@dataclass
class LaunchResult(StageResult):
    """Build measurements and resource usage of an untimed kernel launch."""

    kind: ClassVar[str] = "launch"

    build: BuildStats = field(default_factory=BuildStats)
    const_mem_usage: int = 0
    local_mem_usage: int = 0
    reg_usage: int = 0

    @classmethod
    def from_kernel(cls, kernel, build: BuildStats, **measurements):
        """Collect resource usage from a loaded kernel with this build."""
        return cls(
            build=build,
            const_mem_usage=kernel.const_mem,
            local_mem_usage=kernel.local_mem,
            reg_usage=kernel.reg_usage,
            **measurements,
        )


@register_stage_result
@dataclass
class TimingResult(LaunchResult):
    """
    Result of a timing stage.

    Attributes
    ----------
    build : BuildStats
        Measurements of the timing build, always reported.
    exec_time : list of int
        Execution time measurements for the replayed kernel, one entry per
        measured launch, excluding warmup launches.
    const_mem_usage : int
        Amount of constant memory used by the generated kernel.
    local_mem_usage : int
        Amount of local memory used by the generated kernel.
    reg_usage : int
        Number of registers used per thread by the generated kernel.
    """

    kind: ClassVar[str] = "timing"

    exec_time: List[int] = field(default_factory=list)


class StageStatus(str, Enum):
    """What happened to a stage of an experiment's chain."""

    COMPLETED = "completed"
    """The stage ran to the end, whatever its result says."""
    FAILED = "failed"
    """The stage raised an exception."""
    CANCELLED = "cancelled"
    """An earlier stage blocked or failed, so the stage did not execute."""


@dataclass
class StageOutcome:
    """
    The outcome of one stage of an experiment's chain.

    Attributes
    ----------
    kind : str
        Kind of the stage.
    status : StageStatus
        Whether the stage completed, failed, or was cancelled.
    result : StageResult or None
        The stage's result, set only when it completed.
    error : str
        Why the stage failed, set only when it failed.
    config : dict
        The settings of the stage, whatever its status.
    """

    kind: str
    status: StageStatus
    result: Optional[StageResult] = None
    error: str = ""
    config: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def completed(
        cls, result: StageResult, config: Optional[Mapping[str, Any]] = None
    ) -> "StageOutcome":
        return cls(
            result.kind, StageStatus.COMPLETED, result=result, config=dict(config or {})
        )

    @classmethod
    def failed(
        cls, kind: str, error: str, config: Optional[Mapping[str, Any]] = None
    ) -> "StageOutcome":
        return cls(kind, StageStatus.FAILED, error=error, config=dict(config or {}))

    @classmethod
    def cancelled(
        cls, kind: str, config: Optional[Mapping[str, Any]] = None
    ) -> "StageOutcome":
        return cls(kind, StageStatus.CANCELLED, config=dict(config or {}))

    def to_dict(self) -> Dict[str, Any]:
        """Serialize stage metadata and any completed measurements separately."""
        entry: Dict[str, Any] = {
            "status": self.status.value,
            "config": copy.deepcopy(self.config),
        }
        if self.status is StageStatus.COMPLETED:
            entry["result"] = self.result.to_dict()
        elif self.status is StageStatus.FAILED:
            entry["error"] = self.error
        return entry

    @classmethod
    def from_dict(cls, kind: str, entry: Mapping[str, Any]) -> "StageOutcome":
        """Restore a typed result only for stages that completed."""
        entry = dict(entry)
        status = StageStatus(entry.pop("status"))
        config = entry.pop("config", {})
        if status is StageStatus.COMPLETED:
            result_type = _STAGE_RESULT_TYPES.get(kind)
            if result_type is None:
                raise ValueError(
                    f"Unknown stage kind {kind!r} in experiment result. Please import "
                    "the module that defines its result type before loading the result."
                )
            result = result_type.from_dict(entry.pop("result"))
            outcome = cls.completed(result, config)
        elif status is StageStatus.FAILED:
            outcome = cls.failed(kind, entry.pop("error"), config)
        else:
            outcome = cls.cancelled(kind, config)
        if entry:
            raise TypeError(
                f"Unknown keys in the {status.value} {kind!r} stage entry: "
                f"{', '.join(sorted(entry))}"
            )
        return outcome


@dataclass
class ExperimentResult:
    """Ordered stage outcomes and metadata for one replay experiment.

    Each completed stage stores its measurements under ``stages[kind].result``.
    A stage that raised an exception records its own error. The experiment's
    ``error`` describes failures outside the chain, such as a worker crash.
    """

    stages: Dict[str, StageOutcome] = field(default_factory=dict)
    error: Optional[str] = None
    gpu_id: int = 0
    chain_config: Optional[Dict[str, Any]] = None

    @property
    def failed(self) -> bool:
        """Whether the experiment or any stage raised an error."""
        return self.error is not None or any(
            stage.status is StageStatus.FAILED for stage in self.stages.values()
        )

    @property
    def failure_message(self) -> str:
        """Return the experiment error or the first stage error, if any."""
        if self.error is not None:
            return self.error
        for stage in self.stages.values():
            if stage.status is StageStatus.FAILED:
                return stage.error
        return ""

    @classmethod
    def _from_flat_result(cls, data: Dict[str, Any]) -> "ExperimentResult":
        """Restore a replay saved before verification and timing became stages."""
        error = data.get("error") or None
        if data.get("failed") and not error:
            error = "Replay failed without an error message"
        result = cls(gpu_id=data.get("gpu_id", 0), error=error)
        timed = data.get("executed", False) or bool(data.get("exec_time"))

        # Older errors did not identify the failing stage.
        if error and not (data.get("verified") or timed):
            return result

        verification = VerificationResult(
            verified=data.get("verified", False),
            noop_verifies=data.get("noop_verifies", False),
        )
        result.stages["verification"] = StageOutcome.completed(verification)
        if timed:
            timing = TimingResult(
                build=BuildStats(
                    preprocess_ir_time=data.get("preprocess_ir_time", 0.0),
                    opt_time=data.get("opt_time", 0.0),
                    codegen_time=data.get("codegen_time", 0.0),
                    obj_size=data.get("obj_size", 0),
                ),
                exec_time=data.get("exec_time", []),
                reg_usage=data.get("reg_usage", 0),
                const_mem_usage=data.get("const_mem_usage", 0),
                local_mem_usage=data.get("local_mem_usage", 0),
            )
            result.stages["timing"] = StageOutcome.completed(timing)
        elif not error:
            result.stages["timing"] = StageOutcome.cancelled("timing")
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentResult":
        """Restore the experiment and its typed stage outcomes from nested data."""
        data = copy.deepcopy(data)
        if "stages" not in data and ("executed" in data or "exec_time" in data):
            return cls._from_flat_result(data)
        if "chain" in data:
            data.setdefault("chain_config", data.pop("chain"))
        data["stages"] = {
            kind: StageOutcome.from_dict(kind, entry)
            for kind, entry in data["stages"].items()
        }
        return cls(**data)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize metadata and outcomes in chain order."""
        data = {
            "error": self.error,
            "gpu_id": self.gpu_id,
            "stages": {kind: stage.to_dict() for kind, stage in self.stages.items()},
        }
        if self.chain_config is not None:
            data["chain_config"] = copy.deepcopy(self.chain_config)
        return data
