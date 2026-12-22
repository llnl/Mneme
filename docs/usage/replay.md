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
  launches it `warmup + iterations` times, and reports only the measured iterations.

`mneme replay` prints the result under `"Result"`:

```json
{
  "error": null,
  "gpu_id": 0,
  "chain_config": {
    "short_circuit": true
  },
  "stages": {
    "verification": {
      "status": "completed",
      "config": {
        "record_build_stats": false
      },
      "result": {
        "verified": false,
        "noop_verifies": false
      }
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

`chain_config` holds settings that apply to the entire chain. When
`short_circuit` is true, a stage that does not pass cancels the remaining
stages.
`stages` has one entry per stage of the chain, in chain order.
Each entry has the stage's settings under `config`, such as the timing
stage's `iterations` and `warmup`, and a `status`:

| Status      | Meaning                                                                                       | Other keys                                  |
| ----------- | --------------------------------------------------------------------------------------------- | ------------------------------------------- |
| `completed` | The stage ran to the end, even if its result is negative, such as `verified: false`.         |  `result`, including `build` when available |
| `failed`    | The stage raised an error. The stages after it are cancelled.                                 | `error`                                     |
| `cancelled` | An earlier stage failed, or did not pass in a chain with `short_circuit` set (`--short-circuit`). The stage before the first cancelled one is the one that stopped it. | None                                        |

The verification stage reports `verified` and `noop_verifies`.
If `noop_verifies` is true, the recorded input already matches the recorded
output, so even a kernel that does nothing would verify.
The timing stage reports `exec_time` (one entry per measured iteration, excluding
warmup), `const_mem_usage`, `local_mem_usage`, `reg_usage`, and the
`build` it timed: `preprocess_ir_time`, `opt_time`, `codegen_time` and
`obj_size`.

The top-level `error` is null unless the experiment failed outside a stage,
for example when a worker process died. In Python, `result.failed` checks
this field and the status of each stage. A completed verification with
`verified: false` is a mismatch, so it does not set `result.failed`.

`mneme replay` exits with status 1 on an execution error and logs the
error of a failed stage to standard error.
During `mneme tune`, a worker process whose stage failed sends its result and
then exits, because the error may have left the device unusable; a fresh
worker takes its place. An invalid pass pipeline is the exception, since it
fails before the device is used.

In Python, `ExperimentResult.stages` maps each stage kind to its outcome.
The outcome contains the stage's status, configuration, error and result.
Only a completed stage has a result. Failed and cancelled stages have
`result=None`. When an experiment fails before the chain starts, the stage
mapping is empty.

For a completed default chain, read the measurements from each stage.

```python
if result.stages and all(stage.result is not None for stage in result.stages.values()):
    verified = result.stages["verification"].result.verified
    times = result.stages["timing"].result.exec_time
    opt_time = result.stages["timing"].result.build.opt_time
```

`result.failure_message` gives the experiment's top-level error or the error
of the failed stage. `ExperimentResult.from_dict` requires the nested
`stages` format shown above.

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
`AsyncReplayExecutor` as `stage_chain`. The following excerpt shows the counter stage.

```json
{
  "stages": {
    "counters": {
      "status": "completed",
      "config": {"events": ["SQ_WAVES"]},
      "result": {"counters": {"SQ_WAVES": 40000}}
    }
  }
}
```

Read the completed counter stage's measurements with
`result.stages["counters"].result.counters`.
Different stages can use the same field names because each stage owns its
result. The result kind must match the stage kind.
To report the build a stage used, declare a field
`build: Optional[BuildStats]` and set it to `artifact.stats`.
A stage's `config` holds its dataclass fields; override `config()` to report
other settings.
A stage tells a chain with `short_circuit` set to stop by overriding
`passed(result)` to return false.
The chain is pickled into tuning worker processes, so define stages in an
importable module, and import it before loading saved results that hold its
kind.

### Inspecting replay outputs

Inside a custom stage's `execute` method, compare a named array from the
recording with the result of the latest launch.

```python
import numpy as np

expected = experiment.recording.epilogue["flux"]
artifact = experiment.build(BuildVariant(purge_autoinit=False))
with experiment.load(artifact) as kernel:
    result = kernel.launch(1)
    actual = result.memory["flux"]

np.testing.assert_allclose(actual, expected, rtol=1e-6)
```

`result.memory` reads live device memory while the executor is open.
A later launch overwrites that memory, even for earlier results.
To keep a value, read it before launching again.
Each lookup copies only the requested array into a read-only NumPy array
that remains valid after the executor closes.

### Assigning replay inputs

Use `kernel.inputs` inside the loaded kernel context to change a named input
before launch. Reads return independent NumPy copies. Assign the array back
to update the input that Mneme restores on each subsequent launch.

```python
with experiment.load(artifact) as kernel:
    flux = kernel.inputs["flux"]
    flux.fill(0)
    kernel.inputs["flux"] = flux
    output = kernel.launch(1).memory["flux"]
```

The array must match the recorded shape and dtype. Assignments persist for
the open executor, including across stages. They leave live outputs, recorded
files and the reference epilogue unchanged. Reopen the executor to start
with pristine inputs.
