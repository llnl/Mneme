"""
mneme.replay_stages

The stages a replay experiment executes, and the chain that orders them.

An experiment replays one recorded kernel under one
:class:`~mneme.mneme_types.ExperimentConfiguration`. It executes a
:class:`StageChain`: an ordered sequence of :class:`ReplayStage` objects, each
of which builds the kernel (builds are shared between stages that ask for the
same :class:`BuildVariant`), launches it, and returns its own typed
:class:`~mneme.mneme_types.StageResult`.

Adding a kind of stage means writing one :class:`ReplayStage` subclass and one
registered :class:`~mneme.mneme_types.StageResult` subclass, then appending the
stage to the chain.

Public API
----------
VerificationStage, LaunchStage, TimingStage:
  Verification followed by timed or untimed replay launches.
KernelLaunchStage:
  Shared build and load behavior for kernel launch stages.
StageChain, default_stage_chain:
  The configurable sequence of stages and the chain Mneme uses by default.
"""

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import asdict, dataclass, is_dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar, Dict, Iterator, Optional, Tuple

from mneme import tracing
from mneme.device import DeviceFunction, DeviceModule
from mneme.llvm.buffer import MemBufferRef
from mneme.llvm.module import ModuleRef
from mneme.mneme_logging import logger
from mneme.mneme_types import (
    BuildStats,
    ExperimentConfiguration,
    ExperimentResult,
    LaunchResult,
    StageOutcome,
    StageResult,
    TimingResult,
    VerificationResult,
)
from mneme.profile import GpuKernelTimer, init_profiler

if TYPE_CHECKING:
    from mneme.replay_executor import BaseExecutor
    from mneme.snapshot_arrays import ReplayArrays


@dataclass(frozen=True)
class BuildVariant:
    """
    How a stage wants the kernel built.

    Stages that ask for equal variants share one build within an experiment.
    When removing auto-init leaves the IR unchanged, both variants share the
    purged build.

    Attributes
    ----------
    purge_autoinit : bool
        Whether to remove the auto-initialization memsets Clang inserts before
        running ``config.passes``.
    """

    purge_autoinit: bool


@dataclass
class PreparedIR:
    """
    A preprocessed clone of the recorded kernel's IR, ready to build.

    Attributes
    ----------
    ir_module : ModuleRef
        The preprocessed IR.
    preprocess_ir_time : float
        Time spent preprocessing it.
    purge_time : float
        Time spent removing auto-init from it, or 0 when it was not purged.
    purge_changed : bool
        Whether removing auto-init changed it.
    """

    ir_module: ModuleRef
    preprocess_ir_time: float
    purge_time: float = 0.0
    purge_changed: bool = False


@dataclass
class BuildArtifact:
    """A built kernel: the transformed IR, the device object, and build measurements."""

    ir_module: ModuleRef
    object: MemBufferRef
    stats: BuildStats


class LaunchResult:
    """Access live replay memory for the lifetime of the open executor."""

    def __init__(self, prologue):
        self._prologue = prologue
        self._state = prologue._state

    @cached_property
    def memory(self) -> "ReplayArrays":
        """Each lookup copies the current contents, including later launches."""
        from .snapshot_arrays import ReplayArrays

        return ReplayArrays(self._prologue, self._state)


class LoadedKernel:
    """A kernel loaded on the device, ready to replay against the recorded state."""

    def __init__(
        self,
        name: str,
        function: DeviceFunction,
        config: ExperimentConfiguration,
        prologue,
        epilogue,
    ):
        self.name = name
        self._function = function
        self._config = config
        self._prologue = prologue
        self._epilogue = epilogue

    def launch(self, launches: int) -> LaunchResult:
        """Restore and launch repeatedly, then return a handle to live memory."""
        if launches < 1:
            raise ValueError("Expected at least one launch")
        self._function.profile(
            self._config.grid,
            self._config.block,
            self._prologue._state,
            self._epilogue._state,
            self._config.shared_mem,
            launches,
        )
        return LaunchResult(self._prologue)

    @property
    def reg_usage(self) -> int:
        return self._function.reg_usage

    @property
    def const_mem(self) -> int:
        return self._function.const_mem

    @property
    def local_mem(self) -> int:
        return self._function.local_mem


class BuildCache:
    """Reuse compiled kernels within one experiment configuration."""

    def __init__(
        self,
        executor: "BaseExecutor",
        config: ExperimentConfiguration,
        root_ir: ModuleRef,
    ):
        self.executor = executor
        self.config = config
        self.root_ir = root_ir
        self._artifacts: Dict[BuildVariant, BuildArtifact] = {}
        self._purged_ir: Optional[PreparedIR] = None

    def get_or_build(self, variant: BuildVariant) -> BuildArtifact:
        if variant in self._artifacts:
            return self._artifacts[variant]

        if self._purged_ir is None:
            self._purged_ir = self.executor.prepare_ir(
                self.config, self.root_ir, purge_autoinit=True
            )

        if not self._purged_ir.purge_changed:
            artifact = self.executor.build(self.config, self._purged_ir)
            self._artifacts[BuildVariant(purge_autoinit=True)] = artifact
            self._artifacts[BuildVariant(purge_autoinit=False)] = artifact
            return artifact

        if variant.purge_autoinit:
            prepared = self._purged_ir
        else:
            prepared = self.executor.prepare_ir(
                self.config, self.root_ir, purge_autoinit=False
            )

        artifact = self.executor.build(self.config, prepared)
        self._artifacts[variant] = artifact
        return artifact


class ReplayExperiment:
    """
    One configuration of one recorded kernel, as seen by the stages of a chain.

    It builds the kernel on request, sharing one build per :class:`BuildVariant`,
    and loads builds onto the device.
    """

    def __init__(
        self,
        executor: "BaseExecutor",
        config: ExperimentConfiguration,
        root_ir: ModuleRef,
    ):
        self.executor = executor
        self.config = config
        self.root_ir = root_ir
        self._cache = BuildCache(executor, config, root_ir)
        self.most_recent_artifact: Optional[BuildArtifact] = None

    @property
    def recording(self):
        """The recorded kernel instance used as the replay reference."""
        return self.executor.kernel_descr

    @property
    def kernel_name(self) -> str:
        return self.executor.kernel_descr.kernel_name

    @property
    def noop_verifies(self) -> bool:
        return self.executor.noop_verifies

    def build(self, variant: BuildVariant) -> BuildArtifact:
        """Return the build for ``variant``, building it on first request."""
        artifact = self._cache.get_or_build(variant)
        self.most_recent_artifact = artifact
        return artifact

    @contextmanager
    def load(self, artifact: BuildArtifact) -> Iterator[LoadedKernel]:
        """Load ``artifact`` onto the device for the duration of the ``with`` block."""
        with tracing.span("execution.run"):
            with DeviceModule.from_MemBuffer(artifact.object) as module:
                yield LoadedKernel(
                    self.kernel_name,
                    module.get_function(self.kernel_name),
                    self.config,
                    self.executor.prologue,
                    self.executor.epilogue,
                )

    def replay_matches_recording(self) -> bool:
        """Whether the device memory after the last launch matches the recorded epilogue."""
        return self.executor.prologue == self.executor.epilogue


class ReplayStage(ABC):
    """
    One stage of a replay experiment.

    Subclasses are frozen dataclasses so that a chain pickles into worker
    processes. ``kind`` names the stage and keys its result.
    """

    kind: ClassVar[str]

    def prepare_process(self) -> None:
        """Set up what this stage needs once per process, before the device is used."""

    @abstractmethod
    def execute(self, experiment: ReplayExperiment) -> StageResult:
        """Build, launch, and measure the kernel; return this stage's result."""

    def passed(self, result: StageResult) -> bool:
        """Whether ``result`` counts as a pass; a short-circuiting chain stops at a stage that did not pass."""
        return True

    def config(self) -> Dict[str, Any]:
        """
        The settings of this stage, recorded with its outcome.

        Defaults to the dataclass fields of the stage; a stage that is not a
        dataclass must override it.
        """
        if not is_dataclass(self):
            raise TypeError(
                f"{type(self).__name__} is not a dataclass; override "
                "ReplayStage.config to report its settings"
            )
        return asdict(self)


@dataclass(frozen=True)
class VerificationStage(ReplayStage):
    """
    Launch the kernel once and compare the device memory with the recording.

    Attributes
    ----------
    record_build_stats : bool
        Whether the result reports the measurements of the verification build.
    """

    kind: ClassVar[str] = VerificationResult.kind

    record_build_stats: bool = False

    def execute(self, experiment: ReplayExperiment) -> VerificationResult:
        artifact = experiment.build(BuildVariant(purge_autoinit=False))
        with experiment.load(artifact) as kernel:
            kernel.launch(1)
            with tracing.span("verify.compare") as event:
                verified = experiment.replay_matches_recording()
                event.annotate(
                    verified=verified, noop_verifies=experiment.noop_verifies
                )
        return VerificationResult(
            build=artifact.stats if self.record_build_stats else None,
            verified=verified,
            noop_verifies=experiment.noop_verifies,
        )

    def passed(self, result: VerificationResult) -> bool:
        return result.verified


class KernelLaunchStage(ReplayStage):
    """Build without auto-init memsets, load the kernel, and run its launch stage."""

    def execute(self, experiment: ReplayExperiment) -> LaunchResult:
        artifact = experiment.build(BuildVariant(purge_autoinit=True))
        with experiment.load(artifact) as kernel:
            return self.launch(kernel, artifact.stats)

    @abstractmethod
    def launch(self, kernel: LoadedKernel, build: BuildStats) -> LaunchResult:
        """Launch a loaded kernel and report the stage's measurements."""


@dataclass(frozen=True)
class LaunchStage(KernelLaunchStage):
    """Launch without internal profiling and report build and resource usage."""

    kind: ClassVar[str] = LaunchResult.kind
    launches: int = 1

    def launch(self, kernel: LoadedKernel, build: BuildStats) -> LaunchResult:
        kernel.launch(self.launches)
        return LaunchResult.from_kernel(kernel, build)


@dataclass(frozen=True)
class TimingStage(KernelLaunchStage):
    """
    Run ``warmup + iterations`` launches and read the kernel's resource usage.

    The kernel is built with Clang's auto-init memsets removed. Only measurements after
    warmup are returned.

    Attributes
    ----------
    iterations : int
        Number of measured launches.
    warmup : int
        Number of launches before the measured ones.
    """

    kind: ClassVar[str] = TimingResult.kind

    iterations: int = 3
    warmup: int = 2

    def __post_init__(self):
        if self.iterations < 1:
            raise ValueError("iterations must be a positive integer")
        if self.warmup < 0:
            raise ValueError("warmup must be a non-negative integer")

    def prepare_process(self) -> None:
        init_profiler()

    def launch(self, kernel: LoadedKernel, build: BuildStats) -> TimingResult:
        launches = self.iterations + self.warmup
        with GpuKernelTimer(kernel.name, launches) as timer:
            kernel.launch(launches)
        return TimingResult.from_kernel(
            kernel, build, exec_time=timer.measurements[self.warmup:launches]
        )


@dataclass
class ChainOutcome:
    """The portable result and the local resources needed by the executor."""

    result: ExperimentResult
    last_artifact: Optional[BuildArtifact] = None
    exception: Optional[Exception] = None


@dataclass(frozen=True)
class StageChain:
    """
    The ordered stages every experiment executes.

    Stages execute in order, each inside a trace span named
    ``execution.<kind>``. A stage that raises an exception stops the chain,
    and so, when ``short_circuit`` is set, does a stage whose result did not
    pass (see :meth:`ReplayStage.passed`); the stages after it are cancelled.
    An exception is logged and recorded as the stage's error, so it fails the
    experiment without ending the process that executes the chain.

    Attributes
    ----------
    stages : tuple of ReplayStage
        The stages, at most one per kind.
    short_circuit : bool
        Whether a stage whose result did not pass cancels the stages after it.
    """

    stages: Tuple[ReplayStage, ...]
    short_circuit: bool = False

    def __post_init__(self):
        object.__setattr__(self, "stages", tuple(self.stages))
        if not self.stages:
            raise ValueError("A stage chain needs at least one stage")
        kinds = [stage.kind for stage in self.stages]
        duplicates = sorted({kind for kind in kinds if kinds.count(kind) > 1})
        if duplicates:
            raise ValueError(
                f"A stage chain holds at most one stage per kind; repeated: "
                f"{', '.join(duplicates)}"
            )

    def prepare_process(self) -> None:
        for stage in self.stages:
            stage.prepare_process()

    def config(self) -> Dict[str, Any]:
        """The settings of the chain itself, recorded with each experiment result."""
        return {"short_circuit": self.short_circuit}

    def _execute_stage(
        self, stage: ReplayStage, experiment: ReplayExperiment, config: Dict[str, Any]
    ) -> Tuple[StageOutcome, bool]:
        with tracing.span(f"execution.{stage.kind}", lambda: config):
            result = stage.execute(experiment)
            if result.kind != stage.kind:
                raise ValueError(
                    f"Stage {stage.kind!r} returned a result of kind {result.kind!r}"
                )
            stop = self.short_circuit and not stage.passed(result)
            return StageOutcome.completed(result, config), stop

    def execute(self, experiment: ReplayExperiment) -> ChainOutcome:
        result = ExperimentResult(
            gpu_id=experiment.executor.device_id, chain_config=self.config()
        )
        exception = None
        for position, stage in enumerate(self.stages):
            config = stage.config()
            try:
                outcome, stopped = self._execute_stage(stage, experiment, config)
            except Exception as error:
                logger.error(
                    f"The {stage.kind} stage of record "
                    f"{experiment.executor.record_id} under config "
                    f"{experiment.config} failed: {error!r}"
                )
                logger.debug("Traceback of the failed stage:", exc_info=True)
                exception = error
                outcome = StageOutcome.failed(
                    stage.kind, str(error) or type(error).__name__, config
                )
                stopped = True
            result.stages[stage.kind] = outcome
            if not stopped:
                continue

            remaining = self.stages[position + 1 :]
            for later in remaining:
                result.stages[later.kind] = StageOutcome.cancelled(later.kind, later.config())
            if remaining and exception is None:
                cancelled = [later.kind for later in remaining]
                logger.warning(
                    f"The {stage.kind} stage of record "
                    f"{experiment.executor.record_id} under config "
                    f"{experiment.config} did not pass. "
                    f"Cancelling: {', '.join(cancelled)}."
                )
            break
        return ChainOutcome(result, experiment.most_recent_artifact, exception)


def default_stage_chain(
    iterations: int = 3,
    warmup: int = 2,
    short_circuit: bool = False,
    kernel_timing: bool = True,
) -> StageChain:
    """Verification followed by timing, or untimed launches for external profiling."""
    launch_stage = (
        TimingStage(iterations=iterations, warmup=warmup)
        if kernel_timing
        else LaunchStage(launches=iterations + warmup)
    )
    return StageChain(
        (
            VerificationStage(),
            launch_stage,
        ),
        short_circuit=short_circuit,
    )
