(orchestrator-architecture)=
# How training workers run

The **orchestrator** is the part of a training command that coordinates all the
model fits in one run. For example, when you run
[`mhcflurry class1-train-pan-allele-models`][trainer], the command loads the
training table once, makes a task for each fit, and decides how many can run at
the same time. Each worker fits a model. The orchestrator collects the results
and saves the ensemble.

(ownership-boundary)=
## What runs in the parent process?

The parent prepares the data that every fit needs (`WORKER_CONTEXT`), including
the training rows and allele encodings. It chooses the process count and CPU
thread limits before starting workers. Each worker reads that shared context
and allocates its own training buffers. A serial run executes the same fit in
the parent process.

(training-data-residency)=
## Where does a fit keep its data?

During an affinity fit, [`class1_affinity_training_data.py`][buffers] keeps the
training rows and random negatives on the worker’s device as integer indices.
Each minibatch selects rows from those tensors. The model converts the indices
to amino-acid vectors in its forward pass.

[`random_negative_peptides.py`][negatives] replaces the random negatives each
epoch. The real training rows stay in place. Only [streaming pretraining][network]
uses a PyTorch `DataLoader`. Setting its worker count to zero reads batches in
the fit process. Processing models use their own training buffers.

(parallelism-backends)=
## Local and cluster workers

**Local.** The [worker pool][pool] passes the shared context once to each
spawned worker. Under `fork`, workers inherit it through copy-on-write.
The [planner][planning] checks available host memory before copying the context.
It can read free GPU memory with `nvidia-smi` before the parent initializes CUDA.

**Cluster.** With `--cluster-parallelism`, the [cluster runner][cluster] writes
the context to shared storage and submits jobs using `bsub`, `sbatch`, or `sh`.
Each job loads it once and runs the same training function as a local worker.

(auto-tuned-hardware-knobs)=
## How many fits run at once?

- `--num-jobs auto` chooses the total number of workers. Local automatic CPU
  and MPS training runs serially.
- `--max-workers-per-gpu auto` limits the fits sharing each GPU. For affinity
  and processing training the parent probes one worker per distinct
  architecture. Incomplete measurements limit automatic packing to one worker
  per GPU. See {doc}`auto_sizing_audit` to inspect a run.
- `--dataloader-num-workers auto` sets the number of child processes that
  supply streaming pretraining batches to each fit. The default ceiling is
  four. A serial run or tight CPU or memory budget can reduce it to zero.

### Expert environment overrides

`MHCFLURRY_AUTO_MAX_WORKERS_PER_GPU_PER_WORKER_GB`
: Supply a per-worker GPU memory estimate in GiB when the planner has none.
  Unset by default.

`MHCFLURRY_AUTO_MAX_WORKERS_PER_GPU_HARD_CAP`
: Set an upper limit on automatic workers per GPU. Unset by default.

`MHCFLURRY_AUTO_MAX_WORKERS_PER_GPU_FREE_VRAM_GB`
: Supply free memory in GiB when GPU memory detection is unavailable. Use a
  single value or a comma-separated list. By default, the planner measures it.

`MHCFLURRY_AUTO_DATALOADER_HARD_CAP`
: Limit pretraining data-loader children per fit. Defaults to `4`.

`MHCFLURRY_FAIL_ON_TRAINING_BATCH_SHRINK`
: Set to `1` to stop a run if the affinity minibatch must shrink. Defaults to
  `0` for ordinary runs and `1` in the release workflow.

`MHCFLURRY_TORCH_COMPILE`
: Set to `1` to use `torch.compile` on CUDA. Defaults to `0`.

`MHCFLURRY_TORCH_COMPILE_LOSS`
: Set to `0` to exclude the loss from compilation. Defaults to `1`.

`TORCHINDUCTOR_COMPILE_THREADS`
: Defaults to `auto`. The parent sets the compile-thread budget before workers
  start so that each worker does not start a full set of compiler threads.

`MHCFLURRY_CLUSTER_WORKERS_PER_NODE`
: Set this to the number of jobs sharing a cluster node to divide its CPUs
  among those jobs. Unset by default.

(key-modules)=
## Where to change the code

- [`train_pan_allele_models_command.py`][trainer] constructs tasks, runs fits,
  and saves their results.
- [`workload_planning.py`][workload] estimates resource use.
  [`phase_resources.py`][phases] calculates the final worker limits.
- [`common.py`][common] defines `filter_canonicalizable_alleles`, used by model
  selection and calibration.

[trainer]: https://github.com/openvax/mhcflurry/blob/master/mhcflurry/cli/train_pan_allele_models_command.py
[buffers]: https://github.com/openvax/mhcflurry/blob/master/mhcflurry/class1_affinity_training_data.py
[negatives]: https://github.com/openvax/mhcflurry/blob/master/mhcflurry/random_negative_peptides.py
[network]: https://github.com/openvax/mhcflurry/blob/master/mhcflurry/class1_neural_network.py
[pool]: https://github.com/openvax/mhcflurry/blob/master/mhcflurry/parallelism/worker_pool.py
[planning]: https://github.com/openvax/mhcflurry/blob/master/mhcflurry/parallelism/planning.py
[cluster]: https://github.com/openvax/mhcflurry/blob/master/mhcflurry/cluster_parallelism.py
[workload]: https://github.com/openvax/mhcflurry/blob/master/mhcflurry/workload_planning.py
[phases]: https://github.com/openvax/mhcflurry/blob/master/mhcflurry/parallelism/phase_resources.py
[common]: https://github.com/openvax/mhcflurry/blob/master/mhcflurry/common.py
