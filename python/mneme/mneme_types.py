import copy
import hashlib
import json
import warnings
from ctypes import Structure, c_uint
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any, ClassVar, Dict, Iterable, List, Mapping, Optional, Union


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


_BUILD_STAT_NAMES = tuple(f.name for f in fields(BuildStats))
_EXPERIMENT_FIELDS = ("executed", "failed", "error", "start_time", "end_time", "gpu_id")
_STAGES_KEY = "stages"
_CHAIN_KEY = "chain"
_STAGE_ENTRY_KEYS = ("status", "config", "error")
_STAGE_RESULT_TYPES: Dict[str, type] = {}
_STAGE_RESULT_ATTRIBUTE_OWNERS: Dict[str, type] = {}


@dataclass
class StageResult:
    """
    Result of one stage of a replay stage chain.

    Every subclass names the stage ``kind`` it belongs to and is registered
    under it with :func:`register_stage_result`. :meth:`to_dict` writes the
    result's fields under their own names. A subclass that reports a build
    declares a field ``build`` of type ``Optional[BuildStats]``; it is written
    as a nested dictionary of measurements, and not at all while it is
    ``None``. Stages that ask for the same build share it, so a stage reports
    the build only when its result is meant to account for it.

    Each field and build measurement can also be read directly on an
    :class:`ExperimentResult`, under the name :meth:`attribute_name` gives it.

    Attributes
    ----------
    default_when_absent : bool
        Class attribute. Whether reading one of this kind's attributes on an
        experiment result whose stage did not complete returns its default
        value. Off by default: the read then raises ``AttributeError``.
    """

    kind: ClassVar[str]
    default_when_absent: ClassVar[bool] = False
    unrecorded_build_hint: ClassVar[str] = "the stage did not report its build"

    @classmethod
    def attribute_name(cls, name: str) -> str:
        """
        The name under which field or build measurement ``name`` is read on an
        :class:`ExperimentResult`, and keyed in the deprecated flat format.

        The default is ``name`` itself. Names must be unique among all
        registered kinds and the experiment's own fields, so a kind overrides
        this to name attributes that would otherwise collide.
        """
        return name

    @classmethod
    def _reports_build(cls) -> bool:
        return any(f.name == "build" for f in fields(cls))

    @classmethod
    def _field_attributes(cls) -> Dict[str, str]:
        return {
            f.name: cls.attribute_name(f.name)
            for f in fields(cls)
            if f.name != "build"
        }

    @classmethod
    def _build_attributes(cls) -> Dict[str, str]:
        if not cls._reports_build():
            return {}
        return {name: cls.attribute_name(name) for name in _BUILD_STAT_NAMES}

    @classmethod
    def _attribute_names(cls) -> List[str]:
        return list(cls._field_attributes().values()) + list(
            cls._build_attributes().values()
        )

    def to_dict(self) -> Dict[str, Any]:
        """This result's fields by name, led by ``build`` as a nested dictionary when it is set."""
        data = {}
        if self._reports_build() and self.build is not None:
            data["build"] = asdict(self.build)
        for f in fields(self):
            if f.name != "build":
                data[f.name] = getattr(self, f.name)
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

    def to_flat(self) -> Dict[str, Any]:
        """This result's attributes by name, with build measurements if ``build`` is set."""
        flat = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name != "build":
                flat[self.attribute_name(f.name)] = value
            elif value is not None:
                for name in _BUILD_STAT_NAMES:
                    flat[self.attribute_name(name)] = getattr(value, name)
        return flat

    @classmethod
    def from_flat(cls, data: Mapping[str, Any]) -> "StageResult":
        """
        Build a result from its attributes by name.

        Absent attributes keep their defaults. ``build`` is set when any build
        measurement of this kind is present.
        """
        own = {
            name: data[key]
            for name, key in cls._field_attributes().items()
            if key in data
        }
        build = {
            name: data[key]
            for name, key in cls._build_attributes().items()
            if key in data
        }
        if build:
            own["build"] = BuildStats(**build)
        return cls(**own)

    @classmethod
    def _flat_values_are_defaults(cls, data: Mapping[str, Any]) -> bool:
        defaults = cls(build=BuildStats()) if cls._reports_build() else cls()
        return all(
            data[key] == value
            for key, value in defaults.to_flat().items()
            if key in data
        )


def register_stage_result(cls):
    """
    Class decorator registering a :class:`StageResult` subclass under its ``kind``.

    Apply it above ``@dataclass``. Only registered result kinds can be stored in
    an :class:`ExperimentResult` or loaded by :meth:`ExperimentResult.from_dict`.
    Defining the class raises ``TypeError`` if the kind is already registered,
    if a field takes a name stage entries use (``status``, ``config``,
    ``error``), if two
    of its fields map to the same attribute name, or if one of its attribute
    names is used by another registered kind or by the experiment itself.
    """
    if cls.kind in _STAGE_RESULT_TYPES:
        raise TypeError(f"Stage result kind {cls.kind!r} is already registered")
    reserved = sorted({f.name for f in fields(cls)} & set(_STAGE_ENTRY_KEYS))
    if reserved:
        raise TypeError(
            f"Stage kind {cls.kind!r} has fields named like the keys of every "
            f"stage entry: {', '.join(reserved)}"
        )
    names = cls._attribute_names()
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise TypeError(
            f"Stage kind {cls.kind!r} maps more than one field to: "
            f"{', '.join(repeated)}"
        )
    collisions = []
    for name in names:
        if name in _EXPERIMENT_FIELDS:
            collisions.append(f"{name!r} (an ExperimentResult field)")
        elif name == _STAGES_KEY:
            collisions.append(f"{name!r} (the ExperimentResult stage outcomes)")
        elif name in _STAGE_RESULT_ATTRIBUTE_OWNERS:
            owner = _STAGE_RESULT_ATTRIBUTE_OWNERS[name]
            collisions.append(f"{name!r} (stage kind {owner.kind!r})")
    if collisions:
        raise TypeError(
            f"Stage kind {cls.kind!r} uses attribute names that are already "
            f"taken: {', '.join(collisions)}; override "
            f"{cls.__name__}.attribute_name to name them"
        )
    _STAGE_RESULT_TYPES[cls.kind] = cls
    _STAGE_RESULT_ATTRIBUTE_OWNERS.update(dict.fromkeys(names, cls))
    return cls


@register_stage_result
@dataclass
class VerificationResult(StageResult):
    """
    Result of a verification stage.

    Its fields are read on an experiment result under their own names and its
    build measurements as ``verification_<measurement>``.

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
    default_when_absent: ClassVar[bool] = True
    unrecorded_build_hint: ClassVar[str] = (
        "only a verification stage constructed with "
        "VerificationStage(record_build_stats=True) records it"
    )

    verified: bool = False
    noop_verifies: bool = False
    build: Optional[BuildStats] = None

    @classmethod
    def attribute_name(cls, name: str) -> str:
        return f"verification_{name}" if name in _BUILD_STAT_NAMES else name


@register_stage_result
@dataclass
class TimingResult(StageResult):
    """
    Result of a timing stage.

    Its fields and build measurements are read on an experiment result under
    their own names.

    Attributes
    ----------
    build : BuildStats
        Measurements of the timing build, always reported.
    exec_time : list of int
        Execution time measurements for the replayed kernel, one entry per
        launch, warmup launches included.
    const_mem_usage : int
        Amount of constant memory used by the generated kernel.
    local_mem_usage : int
        Amount of local memory used by the generated kernel.
    reg_usage : int
        Number of registers used per thread by the generated kernel.
    """

    kind: ClassVar[str] = "timing"
    default_when_absent: ClassVar[bool] = True

    build: BuildStats = field(default_factory=BuildStats)
    exec_time: List[int] = field(default_factory=list)
    const_mem_usage: int = 0
    local_mem_usage: int = 0
    reg_usage: int = 0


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
        """
        This outcome's entry in the ``stages`` dictionary of an experiment result.

        It holds ``status`` and the stage's ``config``, then ``error`` when the
        stage failed or the result's fields (see :meth:`StageResult.to_dict`)
        when it completed.
        """
        entry: Dict[str, Any] = {"status": self.status.value, "config": self.config}
        if self.status is StageStatus.COMPLETED:
            entry.update(self.result.to_dict())
        elif self.status is StageStatus.FAILED:
            entry["error"] = self.error
        return entry

    @classmethod
    def from_dict(cls, kind: str, entry: Mapping[str, Any]) -> "StageOutcome":
        """
        Construct the outcome of stage ``kind`` from its :meth:`to_dict` entry.

        Raises
        ------
        ValueError
            If the status is unknown, or the stage completed and ``kind`` has no
            registered result type.
        TypeError
            If the entry holds keys its status does not write.
        """
        entry = dict(entry)
        status = StageStatus(entry.pop("status"))
        config = entry.pop("config", {})
        if status is StageStatus.COMPLETED:
            result_type = _STAGE_RESULT_TYPES.get(kind)
            if result_type is None:
                raise ValueError(
                    f"Unknown stage kind {kind!r} in experiment result; import "
                    "the module that defines its result type (registered with "
                    "@register_stage_result) before loading the result"
                )
            return cls.completed(result_type.from_dict(entry), config)
        allowed = {"error"} if status is StageStatus.FAILED else set()
        unknown = sorted(set(entry) - allowed)
        if unknown:
            raise TypeError(
                f"Unknown keys in the {status.value} {kind!r} stage entry: "
                f"{', '.join(unknown)}"
            )
        return cls(kind, status, config=config, **entry)


class ExperimentResult:
    """
    Result record for a single Mneme record/replay experiment.

    An experiment executes a chain of stages. ``stages`` holds the outcome of
    each stage of the chain, by kind, in chain order: whether the stage
    completed, failed or was cancelled, and the typed result of a completed one.

    :meth:`to_dict` writes the form that crosses process boundaries and that
    tuning persists::

        {"executed": False, "failed": False, "error": "",
         "start_time": "...", "end_time": "...", "gpu_id": 0,
         "chain": {"short_circuit": True},
         "stages": {
           "verification": {"status": "completed",
                            "config": {"record_build_stats": False},
                            "verified": False, "noop_verifies": False},
           "timing": {"status": "cancelled",
                      "config": {"iterations": 3, "warmup": 2}}}}

    ``chain`` holds the settings of the chain itself. Each stage entry holds
    its ``status`` and its stage's ``config``, then ``error`` for a failed
    stage or the fields of its result for a completed one (see
    :meth:`StageResult.to_dict`). A cancelled stage holds no more; the stage
    before the first cancelled one stopped the chain. An experiment that
    failed outside any stage, e.g. because its worker process died, has no
    stage entries and no ``chain``.

    :meth:`from_dict` also reads the deprecated flat format, which held the
    verification and timing fields at the top level with no ``stages``. A
    stage counts as completed there when any of its keys holds a value other
    than its default, so a flat result whose verification failed with
    ``noop_verifies`` false reads as having no verification stage; its
    attribute reads return the same values either way.

    Every stage result field can be read directly on the experiment result
    (``result.exec_time``, ``result.verified``), under the name
    :meth:`StageResult.attribute_name` gives it. Reading one of a completed
    stage returns the stored value; reading one of a stage that did not
    complete returns a fresh default if its kind sets ``default_when_absent``
    and raises ``AttributeError`` otherwise, as does reading a build
    measurement that was not recorded. These attributes cannot be assigned on
    the experiment result; set them on the stage result.

    Attributes
    ----------
    stages : dict of str to StageOutcome
        Outcome of each stage by kind.
    executed : bool
        Whether every stage of the chain completed.
    failed : bool
        Whether a stage failed or the experiment failed outside any stage
        (e.g., recording load, worker crash).
    error : str
        Description of a failure outside any stage; a failed stage holds its
        own error.
    start_time : str
        ISO 8601 timestamp for when the experiment started.
    end_time : str
        ISO 8601 timestamp for when the experiment finished.
    gpu_id : int
        Identifier of the GPU device on which the experiment ran.
    chain : dict or None
        Settings of the chain that executed the stages, or ``None`` when no
        chain executed.
    """

    def __init__(
        self,
        stages: Iterable[Union[StageOutcome, StageResult]] = (),
        *,
        executed: Optional[bool] = None,
        failed: bool = False,
        error: str = "",
        start_time: str = "",
        end_time: str = "",
        gpu_id: int = 0,
        chain: Optional[Mapping[str, Any]] = None,
        **stage_attributes: Any,
    ):
        """
        Parameters
        ----------
        stages : iterable of StageOutcome or StageResult
            Outcomes of the stages of the chain, at most one per kind, in chain
            order. A bare result stands for a stage that completed with it.
        executed : bool, optional
            Defaults to whether there are stages and every one completed.
        failed : bool
            Whether the experiment failed outside any stage; a failed stage
            sets it too.
        chain : mapping, optional
            Settings of the chain that executed the stages.
        stage_attributes
            Stage result attributes by name, read the way :meth:`from_dict`
            reads the deprecated flat format. A kind cannot be given both ways.
        """
        self.stages: Dict[str, StageOutcome] = {}
        for stage in stages:
            if isinstance(stage, StageResult):
                stage = StageOutcome.completed(stage)
            self._add_stage(stage)

        unknown = sorted(set(stage_attributes) - set(_STAGE_RESULT_ATTRIBUTE_OWNERS))
        if unknown:
            raise TypeError(f"Unknown experiment result fields: {', '.join(unknown)}")
        for kind, result_type in _STAGE_RESULT_TYPES.items():
            given = {
                name: value
                for name, value in stage_attributes.items()
                if _STAGE_RESULT_ATTRIBUTE_OWNERS[name] is result_type
            }
            if not given:
                continue
            if kind in self.stages:
                raise ValueError(
                    f"Stage kind {kind!r} was given both as an outcome and as "
                    "attributes"
                )
            if not result_type._flat_values_are_defaults(given):
                self._add_stage(StageOutcome.completed(result_type.from_flat(given)))

        if executed is None:
            executed = bool(self.stages) and all(
                stage.status is StageStatus.COMPLETED
                for stage in self.stages.values()
            )
        self.executed = executed
        self.failed = failed or any(
            stage.status is StageStatus.FAILED for stage in self.stages.values()
        )
        self.error = error
        self.start_time = start_time
        self.end_time = end_time
        self.gpu_id = gpu_id
        self.chain = None if chain is None else dict(chain)

    def _add_stage(self, stage: StageOutcome) -> None:
        if stage.result is not None and (
            _STAGE_RESULT_TYPES.get(stage.kind) is not type(stage.result)
        ):
            raise TypeError(
                f"{type(stage.result).__name__} is not the registered result "
                f"type of stage kind {stage.kind!r}"
            )
        if stage.kind in self.stages:
            raise ValueError(f"Duplicate outcome for stage kind {stage.kind!r}")
        self.stages[stage.kind] = stage

    def _completed_result(self, kind: str) -> Optional[StageResult]:
        stage = self.__dict__.get("stages", {}).get(kind)
        if stage is None or stage.status is not StageStatus.COMPLETED:
            return None
        return stage.result

    def __getattr__(self, name: str) -> Any:
        owner = _STAGE_RESULT_ATTRIBUTE_OWNERS.get(name)
        if owner is None:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            )
        stage_result = self._completed_result(owner.kind)
        if stage_result is None:
            if not owner.default_when_absent:
                raise AttributeError(
                    f"{name!r} belongs to the {owner.kind!r} stage, which did "
                    "not complete"
                )
            stage_result = owner()
        flat = stage_result.to_flat()
        if name not in flat:
            raise AttributeError(
                f"{name!r} was not recorded; {owner.unrecorded_build_hint}"
            )
        return flat[name]

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _STAGE_RESULT_ATTRIBUTE_OWNERS:
            raise AttributeError(
                f"{name!r} belongs to the "
                f"{_STAGE_RESULT_ATTRIBUTE_OWNERS[name].kind!r} stage result; "
                "set it there"
            )
        super().__setattr__(name, value)

    @property
    def verification(self) -> Optional[VerificationResult]:
        """The verification stage's result, or ``None`` if it did not complete."""
        return self._completed_result(VerificationResult.kind)

    @property
    def timing(self) -> Optional[TimingResult]:
        """The timing stage's result, or ``None`` if it did not complete."""
        return self._completed_result(TimingResult.kind)

    @property
    def verified(self) -> bool:
        """Whether a verification stage completed and the replay matched the recording."""
        return self.verification is not None and self.verification.verified

    @property
    def failure_message(self) -> str:
        """The experiment's own error, else the error of its failed stage, else ``""``."""
        if self.error:
            return self.error
        for stage in self.stages.values():
            if stage.status is StageStatus.FAILED:
                return stage.error
        return ""

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExperimentResult):
            return NotImplemented
        return self.__dict__ == other.__dict__

    def __repr__(self) -> str:
        fields_repr = ", ".join(f"{k}={v!r}" for k, v in self.__dict__.items())
        return f"ExperimentResult({fields_repr})"

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentResult":
        """
        Construct an experiment result from a dictionary.

        Parameters
        ----------
        data : dict
            Dictionary as written by :meth:`to_dict` (see the class
            docstring), or in the deprecated flat format, which emits a
            ``DeprecationWarning``. Absent fields keep their default values,
            so dictionaries written before a field existed still load. The
            values are copied.

        Returns
        -------
        ExperimentResult
            A new result instance initialized from ``data``.

        Raises
        ------
        ValueError
            If a completed stage's kind has no registered result type.
        TypeError
            If ``data`` holds a key that no experiment field or stage owns.
        """
        data = copy.deepcopy(dict(data))
        stages = data.pop(_STAGES_KEY, None)
        if stages is None:
            warnings.warn(
                "Experiment results in the flat format, without 'stages', are "
                "deprecated; saving this result again writes it in the nested "
                "format with one entry per stage under 'stages'",
                DeprecationWarning,
                stacklevel=2,
            )
            return cls(**data)
        chain = data.pop(_CHAIN_KEY, None)
        unknown = sorted(set(data) - set(_EXPERIMENT_FIELDS))
        if unknown:
            raise TypeError(f"Unknown experiment result fields: {', '.join(unknown)}")
        return cls(
            [StageOutcome.from_dict(kind, entry) for kind, entry in stages.items()],
            chain=chain,
            **data,
        )

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the result record to a dictionary.

        Returns
        -------
        dict
            A JSON-/YAML-serializable dictionary representation of the result
            (see the class docstring for its keys).
        """
        data: Dict[str, Any] = {name: getattr(self, name) for name in _EXPERIMENT_FIELDS}
        if self.chain is not None:
            data[_CHAIN_KEY] = self.chain
        data[_STAGES_KEY] = {
            kind: stage.to_dict() for kind, stage in self.stages.items()
        }
        return copy.deepcopy(data)
