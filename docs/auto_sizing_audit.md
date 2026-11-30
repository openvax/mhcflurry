(resource-planning-guarantees)=
# How MHCflurry chooses worker counts

When you leave the worker count on `auto`, MHCflurry estimates how many fits
can run together. For GPU training it checks that estimate by running one
worker through training and validation. If a run starts fewer workers than
you expected, its sizing report shows which limit it reached.

(sizing-launch-report)=
## Inspecting a launch

Open `sizing-<workload>.json` beside the output models, or in the model
directory for calibration. Set `MHCFLURRY_SIZING_DIR` to collect these
reports elsewhere. The report covers local serial runs and worker pools.

1. Check the number of tasks and the requested worker count. Four fits can
   use at most four workers, however many GPUs are available.
2. Check free GPU memory at launch, the shared reserve, and the largest
   measured phase. Validation can use more memory than a training step.
3. Compare the final pool size with the memory budget assigned to each worker.
   A missing measurement can explain why a GPU gets just one worker.

(planner-invariants)=
## What limits the worker count?

The [planner][planner] reserves 10% of GPU memory (at least 1 GiB) once per GPU, then divides the rest among
workers sharing that GPU. It also accounts for host RAM, CPUs, data-loader
children, and the number of tasks. A worker can grow its allocations only
within its own budget and the memory still available on the device.

The [training probe][probe] loads a real fold, takes an optimizer step with
the configured minibatch, and runs validation. If affinity pretraining is
enabled, it also runs one streaming step and its validation. The probe records
the PyTorch allocator peak and samples GPU memory through the driver. The
driver reading includes the CUDA context and allocations outside PyTorch.
When a container hides per-process usage, the isolated probe can measure
device use against a baseline taken before CUDA initialization.

A measurement can reduce automatic concurrency. If the driver reading is
missing or the probe is incomplete, the planner allows one worker per GPU.
The same limit applies when calibration knows only its cache size. Explicit
worker counts take precedence. See {doc}`configuration` for the controls.

## How processing batches are sized

With automatic CUDA batch sizing, MHCflurry loads the processing model and
encoded inputs, then tries a batch. An out-of-memory error halves the trial
size. The chosen batch must fit both the estimate and a successful trial.
If allocator counters are unavailable, the successful trial still supplies
the upper bound. A later allocation failure can trigger another reduction.
An explicit batch size bypasses automatic calibration.

(hardware-validation-matrix)=
## How the planner is tested

The [capacity tests][matrix] supply GPU memory, host RAM, CPU counts, and task
counts for CPU-only, single-GPU, and multi-GPU machines. They check both the
initial estimate and the plan after measurement. The [phase tests][tests]
replay a validation memory spike and check that lower capacity cannot produce
a larger automatic pool.

## Limits

Host memory estimates for workers, data loaders, and random negatives are
approximate. Other processes can also consume memory after launch. Release
training stops if an affinity minibatch must shrink because changing the
batch size can change the trained weights.

[planner]: https://github.com/openvax/mhcflurry/blob/master/mhcflurry/parallelism/phase_resources.py
[probe]: https://github.com/openvax/mhcflurry/blob/master/mhcflurry/parallelism/training_probe.py
[matrix]: https://github.com/openvax/mhcflurry/blob/master/test/test_hardware_autosizing_matrix.py
[tests]: https://github.com/openvax/mhcflurry/blob/master/test/test_phase_resources.py
