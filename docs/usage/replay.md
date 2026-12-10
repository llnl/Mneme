# Replay

The `mneme replay` command re-executes a previously recorded GPU kernel
in isolation, using the artifacts produced during recording.
For full CLI details, see [CLI → mneme replay](cli.md#mneme-replay).

## Verification

After executing the kernel, Mneme compares the resulting device memory
state against the recorded **epilogue** snapshot.  The verification
stage of the replay result reports `"verified": true` when the
comparison passes for every recorded memory blob.
When the comparison fails, `mneme replay` exits with status 3
(see [CLI → Exit status](cli.md#exit-status)).

By default the comparison is **byte-exact**.  If the application
annotated device buffers with `mneme::annotate()` before the recorded
launch, Mneme uses the stored metadata (data type, threshold, norm)
instead.  This allows replay to accept numerically equivalent results
that differ at the bit level — essential when exploring alternative
optimization pipelines or launch configurations.

For a detailed explanation of the annotation API, metadata fields,
threshold semantics, and a complete example, see
**[Usage → Verification](verification.md)**.

## Handling Large Snapshots

When your prologue and epilogue snapshots are large replay startup
time can dominate total replay time. Try setting `--epilogue-format`
to `diff` to minimize data copied from disk and to the device. 
Furthermore, the `--buffer-size` argument allows you to control the
size of the pinned host buffer used to copy data to the device. You
can try values, e.g. `4MiB`, `512KiB`, etc., to tune performance to 
your system; the default is `32MiB`.

Mneme is ultimately bottlenecked by the disk read bandwidth and host to
device memory bandwidth. Ensure your snapshots are stored on a fast
filesystem if possible.

## Replay result

A replay executes a chain of **stages** on the kernel.
By default the chain has two:

- `verification` builds the kernel, launches it once, and compares the
  device memory with the recording;
- `timing` builds the kernel without Clang's auto-initialization memsets,
  launches it `warmup + iterations` times, and measures every launch.

`mneme replay` prints the result under `"Result"`:

```json
{
  "executed": false,
  "failed": false,
  "error": "",
  "start_time": "",
  "end_time": "",
  "gpu_id": 0,
  "chain": {
    "short_circuit": true
  },
  "stages": {
    "verification": {
      "status": "completed",
      "config": {
        "record_build_stats": false
      },
      "verified": false,
      "noop_verifies": false
    },
    "timing": {
      "status": "cancelled",
      "config": {
        "iterations": 3,
        "warmup": 2
      }
    }
  }
}
```

This replay used `--short-circuit` with a kernel that does not reproduce the
recorded output, so verification stopped the chain.

`chain` holds the settings of the chain itself: `short_circuit` is true when
a stage that did not pass, such as a failed verification, cancels the stages
after it.
`stages` has one entry per stage of the chain, in chain order.
Each entry has the stage's settings under `config`, such as the timing
stage's `iterations` and `warmup`, and a `status`:

| Status      | Meaning                                                                                       | Other keys                                  |
| ----------- | --------------------------------------------------------------------------------------------- | ------------------------------------------- |
| `completed` | The stage ran to the end, even if its result is negative, such as `verified: false`.         | The stage's result fields, and `build` if the stage reports the build it used |
| `failed`    | The stage raised an error. The stages after it are cancelled.                                 | `error`                                     |
| `cancelled` | An earlier stage failed, or did not pass in a chain with `short_circuit` set (`--short-circuit`). The stage before the first cancelled one is the one that stopped it. | None                                        |

The verification stage reports `verified` and `noop_verifies`.
If `noop_verifies` is true, the recorded input already matches the recorded
output, so even a kernel that does nothing would verify.
The timing stage reports `exec_time` (one entry per launch, warmup launches
included), `const_mem_usage`, `local_mem_usage`, `reg_usage`, and the
`build` it timed: `preprocess_ir_time`, `opt_time`, `codegen_time` and
`obj_size`.

The top-level fields summarize the experiment:

- `executed` is true when every stage completed.
- `failed` is true when a stage failed or the experiment failed outside any
  stage, for example when a tuning worker process died. `error` describes
  only failures outside any stage; such a result has no stage entries and
  no `chain`, because Mneme cannot tell which stage was running.

`mneme replay` exits with status 1 when the result has `failed: true`, and
logs the error of a failed stage to standard error.
During `mneme tune`, a worker process whose stage failed sends its result and
then exits, because the error may have left the device unusable; a fresh
worker takes its place. An invalid pass pipeline is the exception, since it
fails before the device is used.

From Python, `ExperimentResult.stages` maps each stage kind to its outcome
(`status`, `result`, `error`), and the result fields of
completed stages can be read directly, as in `result.verified` or
`result.exec_time`.
`result.failure_message` gives the error of a failed experiment wherever it
happened: the top-level `error`, else the error of the failed stage.

!!! warning "Deprecated flat result format"
    Mneme versions before stage chains wrote the result as one flat
    dictionary, with keys such as `verified`, `exec_time` and `opt_time` at
    the top level and no `stages`. `ExperimentResult.from_dict` still loads
    such results, for example from older tuning databases, and emits a
    `DeprecationWarning`; a stage counts as completed when any of its keys
    holds a non-default value. A result saved again is written in the nested
    format. Support for the flat format will be removed in a future release.

## Adding a stage

A stage is a frozen dataclass deriving from `ReplayStage`, with a `kind` and
an `execute` method that returns its result. The result type derives from
`StageResult` and is registered under the same kind.
For example, a stage that reads hardware performance counters:

```python
from dataclasses import dataclass, field
from typing import ClassVar, Dict, Tuple

from mneme.mneme_types import StageResult, register_stage_result
from mneme.replay_stages import (
    BuildVariant,
    ReplayExperiment,
    ReplayStage,
    StageChain,
    TimingStage,
    VerificationStage,
)


@register_stage_result
@dataclass
class CounterResult(StageResult):
    kind: ClassVar[str] = "counters"

    counters: Dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class CounterStage(ReplayStage):
    kind: ClassVar[str] = CounterResult.kind

    events: Tuple[str, ...] = ("SQ_WAVES",)

    def execute(self, experiment: ReplayExperiment) -> CounterResult:
        artifact = experiment.build(BuildVariant(purge_autoinit=True))
        with experiment.load(artifact) as kernel:
            with CounterSession(self.events) as session:  # your profiler
                kernel.launch(1)
        return CounterResult(counters=session.values())


chain = StageChain(
    (VerificationStage(), TimingStage(iterations=5), CounterStage()),
    short_circuit=True,
)
```

Stages that ask for the same `BuildVariant` share one build, so this stage
reuses the timing build. Pass the chain to `BaseExecutor` or
`AsyncReplayExecutor` as `stage_chain`. Its result appears under its kind:

```json
"stages": {
  "verification": {"status": "completed", "config": {...}, "verified": true, "noop_verifies": false},
  "timing": {"status": "completed", "config": {...}, "build": {...}, "exec_time": [...], ...},
  "counters": {"status": "completed", "config": {"events": ["SQ_WAVES"]}, "counters": {"SQ_WAVES": 40000}}
}
```

The fields of a completed stage can also be read on the experiment result,
here as `result.counters`.
A result field that has the same name as another stage's field or an
experiment field must be renamed by overriding `StageResult.attribute_name`.
To report the build a stage used, declare a field
`build: Optional[BuildStats]` and set it to `artifact.stats`.
A stage's `config` holds its dataclass fields; override `config()` to report
other settings.
A stage tells a chain with `short_circuit` set to stop by overriding
`passed(result)` to return false.
The chain is pickled into tuning worker processes, so define stages in an
importable module, and import it before loading saved results that hold its
kind.
