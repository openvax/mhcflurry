# Release workflows

Maintainer tools for retraining, evaluating, synchronizing, packaging, and
publishing model artifacts. Prediction users do not need these scripts.

Run these workflows from a clean source checkout containing `scripts/`, with
MHCflurry and the chosen backend dependencies installed. A wheel-only
installation provides prediction and low-level training commands, but not these
repository orchestration scripts.

See the [2.6 Hitlist data refresh plan](hitlist-2.6.md) for the proposed paired comparison.

## End-to-end workflow

Run the release orchestration workflow from a clean checkout:

```shell
MHCFLURRY_RELEASE_RECIPE=final-2.3.0-candidate-v2 \
scripts/release/retrain_evaluate_deploy.sh \
    --run-dir /path/to/release-run \
    --release 2.3.0 \
    --backend local
```

Check supported execution backends and local `runplz` credential readiness
offline with:

```shell
mhcflurry train cloud-backends
```

The workflow runs these stages in order:

1. Build and persist the pMHC and sample manifests for the frozen release
   holdout (all monoallelic samples for affinity; PMID 31154438 for processing
   and presentation).
2. Train affinity outside the benchmark pMHC intersection and known source
   samples/studies, and presentation outside the multiallelic holdout samples.
3. Validate the recorded exclusions in final training artifacts. These checks
   do not certify complete biological-sample separation when lineage is missing.
4. Compare the new models with a configured public release or run directory,
   restricted to the frozen component-specific evaluation samples.
5. Render diagnostic plots and a combined PDF.
6. Copy remote artifacts back when using a remote backend.
7. Optionally package or deploy model archives.

Each stage has a `--skip-*` option for controlled resumption. Logs and
`status.tsv` are written under `<run-dir>/workflow_logs/`. Deployment is off by
default.

Use the [training-sample audit](../../docs/training_provenance.md) before claiming
sample-disjoint evaluation. It covers the union of pretraining, training,
development and selection across every compared model. Historical affinity and
external predictor lineage may remain unresolved; preserve that caveat.

The script `scripts/release/retrain_evaluate_deploy.sh` coordinates local or
remote training, provenance validation, evaluation, plotting, optional GCS
experiment archiving (`--archive-bucket`), and optional deployment. All remote
and HPC backends share `mhcflurry.cloud_training` and `runplz>=5.35.1,<6`.

## Monitor a release

The full release writes `status/current.json` under the run directory.
Read it where the worker runs or copy just that directory. These commands
do not start compute or contact a cloud API.

```bash
# Local run
mhcflurry training-status --run-dir /runs/release
mhcflurry training-status --run-dir /runs/release --json

# SSH worker
ssh trainer 'mhcflurry training-status --run-dir /runs/release'

# brev-existing worker, using the instance's SSH alias and its release path
ssh my-brev-instance 'mhcflurry training-status --run-dir /out/release'

# Read a copy offline
mkdir -p ./copy/status
rsync -a trainer:/runs/release/status/ ./copy/status/
mhcflurry training-status --run-dir ./copy
```

The schema 1 snapshot is replaced atomically. Stage and model events
accumulate in `status/events.jsonl`. Timestamps are Unix seconds. Progress
uses the planned queue and saved models, including work already present
on resume. The rate covers up to 20 new completions. The ETA starts after
the first new save and applies only to that queue. For parallel work the
display shows the most recently started active item. The JSON field
`progress.active` includes all reported items until their saves complete.
Stages without a model count have no ETA.

The worker samples GPU usage, memory and power every 30 seconds when
`nvidia-smi` is available. Set `MHCFLURRY_GPU_TELEMETRY=0` to disable it.
A running snapshot over two minutes old can indicate a stale copy. A
30-minute pause between saves is a prompt to inspect worker logs. Neither
signal establishes that a provider has stopped billing. Use `runplz status`
for provider state and `runplz collect` for detached outputs.

## runplz 5.35.1 configuration

- GCP fallback zones and capacity waits use `PlacementPolicy`. Set
  `RUNPLZ_GCP_FAILOVER_ON_QUOTA=1` with fallback zones to try another
  placement after quota exhaustion. This does not opt into on-demand pricing.
- To reuse a provider-specific artifact, set `RUNPLZ_GCP_BAKED_ENVIRONMENT`,
  `RUNPLZ_AWS_BAKED_ENVIRONMENT` or `RUNPLZ_SLURM_BAKED_ENVIRONMENT` to the
  driver-side path of a `BakedEnvironment.to_json()` file. The native
  interpreter or Slurm image needs the release dependencies. For GCP use
  an attached native worker with deletion enabled. Supply a single source
  for the AMI or Slurm image.
- Detached Modal and Slurm runs use `launch_controller` and save a
  `ControllerHandle` in the submission directory. The original CPU, memory,
  disk and timeout requests are preserved. GCP keeps its existing worker
  deadline and durable output checks. The driver waits for pending VM
  deletions on leaving `teardown_scope`.

## Choose a backend

Install cloud and HPC support once in the driver environment:

```shell
pip install "mhcflurry[cloud]"   # installs runplz>=5.35.1,<6
```

### Existing machines (no cloud resource creation)

| Backend | Use it when | Required options & credentials |
|---|---|---|
| `local` | This machine has the compute and storage. | Local Python/PyTorch environment; no cloud credentials. |
| `ssh` | Training in a specific remote checkout. | `--remote`, `--remote-repo`, `--remote-run-dir`; local `ssh`/`rsync` keys or `~/.ssh/config`. |
| `brev-existing` | A named Brev instance already exists. | `--brev-instance NAME`; `brev login`, `ssh`, `rsync`. |

### Provisioned cloud backends (require `--confirm-provision` on live runs)

Live runs on provisioned cloud backends refuse to launch unless you pass
`--confirm-provision` (or `MHCFLURRY_CONFIRM_PROVISION=1`). Use `--dry-run`
first to inspect the resource request and exact `runplz` commands without
creating resources.

| Backend | Use it when | Required options & credentials |
|---|---|---|
| `brev-provision` | Select or create a Brev GPU box (default `--on-finish stop`). | `brev login`, `ssh`, `rsync`; optional `--brev-provider` / `--brev-instance-type`. |
| `gcp` | Provision a Google Cloud Compute Engine GPU VM (default `--on-finish delete`). | `--gcp-project PROJECT --gcp-zone ZONE`; `gcloud auth login`, `ssh`, `rsync`. Supports `--detach` (with `--gcp-outputs-uri gs://...`). |
| `aws` | Provision an AWS EC2 GPU instance (default `--on-finish delete`). | `--aws-region REGION --aws-key-name KEY`; `aws configure` or SSO, EC2 key pair (`--aws-ssh-key-path`), `ssh`, `rsync`. |
| `modal` | Run on managed Modal GPU containers. | `modal setup` (or `MODAL_TOKEN_ID` + `MODAL_TOKEN_SECRET`). Supports `--detach` with `--modal-volume NAME`. |

### HPC batch scheduler

| Backend | Use it when | Required options & credentials |
|---|---|---|
| `slurm` | Submit to an HPC cluster via `sbatch` (rootless Apptainer by default). | Local `sbatch`/`squeue`/`sacct` or `--slurm-host HOST` over SSH; optional `--slurm-partition`, `--slurm-gpu-partition`, `--slurm-account`, `--slurm-qos`, `--slurm-gres`, `--detach`. |

### Backend examples

Preview any remote backend offline without provisioning compute:

```shell
mhcflurry train cloud-backends
runplz doctor
scripts/release/retrain_evaluate_deploy.sh \
    --run-dir /path/to/release-run --release 2.3.0 \
    --backend gcp --gcp-project my-proj --gcp-zone us-central1-a \
    --gpu A100,H100 --min-gpus 4 --dry-run
```

Launch on Google Cloud Compute Engine (attached, auto-collects outputs into `--run-dir` and deletes the VM on exit):

```shell
scripts/release/retrain_evaluate_deploy.sh \
    --run-dir /path/to/release-run --release 2.3.0 \
    --backend gcp --gcp-project my-proj --gcp-zone us-central1-a \
    --gcp-fallback-zones us-central1-b,us-central1-c \
    --gpu A100 --min-gpus 4 --on-finish delete \
    --confirm-provision
```

Launch on AWS EC2 (EC2 A100 shapes are 8×A100 such as `p4d.24xlarge`; pass `--gpu L40S --min-gpus 4` or `--aws-instance-type` for other shapes):

```shell
scripts/release/retrain_evaluate_deploy.sh \
    --run-dir /path/to/release-run --release 2.3.0 \
    --backend aws --aws-region us-east-1 --aws-key-name my-key \
    --aws-ssh-key-path ~/.ssh/my-key.pem \
    --gpu A100 --min-gpus 8 --on-finish delete \
    --confirm-provision
```

Launch detached on Modal with a persistent output volume (resumable across 24-hour windows):

```shell
scripts/release/retrain_evaluate_deploy.sh \
    --run-dir /path/to/modal-submission --release 2.3.0 \
    --backend modal --detach \
    --modal-volume mhcflurry-model-training \
    --modal-release-out /out/runs/mhcflurry-2.3.0 \
    --confirm-provision
runplz status  --outputs-dir /path/to/modal-submission
runplz tail -f --outputs-dir /path/to/modal-submission
runplz collect --outputs-dir /path/to/modal-submission
```

Submit to a Slurm cluster over SSH (or omit `--slurm-host` on a login node):

```shell
scripts/release/retrain_evaluate_deploy.sh \
    --run-dir /path/to/slurm-run --release 2.3.0 \
    --backend slurm --slurm-host login.cluster.edu \
    --slurm-gpu-partition a100-gpu --slurm-account my-lab \
    --gpu A100 --min-gpus 4 --detach
runplz status  --outputs-dir /path/to/slurm-run
runplz collect --outputs-dir /path/to/slurm-run
```

Launch on an existing SSH host:

```shell
scripts/release/retrain_evaluate_deploy.sh \
    --run-dir /path/to/release-run --release 2.3.0 \
    --backend ssh --remote gpu-box \
    --remote-repo /home/user/mhcflurry --remote-run-dir /data/release-run
```

All attached remote backends (`ssh`, `brev-*`, `gcp`, `aws`, `modal`, `slurm`)
deliver a standard local `--run-dir` that evaluation, plotting, GCS archiving
(`--archive-bucket gs://...`), and deployment validation consume unchanged.

SSH authentication comes from the local `ssh` and `rsync` configuration. Before
training, the workflow verifies the remote commit and tracked worktree so model
provenance cannot be stamped from a different checkout.

By default every remote backend synchronizes its outputs before local
evaluation, plotting, or deployment. `--no-sync-remote-output` (for `ssh` and
`brev-*`) is an explicit training-only mode: combine it with `--skip-eval
--skip-plots` and leave deployment disabled. SSH runs validate the completed
models on the remote host before returning success, and the `runplz` launcher
performs the same artifact-only validation inside the remote job. For Brev,
deletion and delete-on-stop-failure cleanup are rejected because the instance
disk holds the only artifact copy.

## Brev selection, synchronization, and cleanup

Install `runplz>=5.35.1,<6` (`pip install "mhcflurry[cloud]"`) in the
environment that runs the launcher. The release script checks that the
interpreter selected by the `runplz` executable satisfies `>=5.35.1,<6` and
(when editable) has a clean git checkout. The remote container image installs
the same `runplz>=5.35.1,<6` range.

`brev-provision` defaults to automatic inventory selection using the release
workload requirements: 4 A100-class GPUs with at least 35 GB VRAM each, 32 CPUs,
300 GB RAM, and 1 TB disk. No resource environment variables are required.

Use one of these options only when the default selection is unsuitable:

- `--brev-provider gcp`, `denvr`, or `denvr-80gb` selects a common release
  shape.
- `--brev-instance-type TYPE` selects an exact Brev type and takes precedence
  over automatic provider selection.
- `--brev-exclude-providers PREFIXES` removes provider/type prefixes from
  automatic candidates.

The wrapper verifies remote completion and copies artifacts before changing the
instance state. The default `--brev-on-finish stop` stops a successful or failed
run after synchronization. Use `delete` for disposable instances or `leave`
only for active debugging. If a provisioned instance remains running after a
successful stop request, the default stop-failure policy deletes it after
artifacts are safe locally.

`--brev-sync-mode release` copies the artifacts needed for evaluation and
publication: selected models, logs, events, telemetry, comparison prediction
tables and summaries, plots, and generated configuration. This keeps a synced
run sufficient for a later plot-only resume after the remote instance is
cleaned up. Use `--brev-sync-mode full` only for a deliberate post-mortem that
needs every candidate model and training intermediate table.

## Release profiles and performance

`--release-profile full` is the default. It trains the complete processing set:
`with_flanks`, `no_flank`, and `short_flanks`. The frozen 2.3.0 v2 recipe uses an eight-network short-flank/boundary hybrid
for presentation. The independently trained `with_flanks` predictor uses
15-residue flanks and is a diagnostic component, not that hybrid. Without an
explicit recipe preset, the generic workflow uses its own documented defaults;
it does not reproduce the released weight recipe.

Optional profiles are:

- `fast-8xa100`: selects the common 8×A100 80 GB Brev shape when no machine
  override was supplied.
- `minimal-processing`: omits `short_flanks` from both training and evaluation.
- `fast-minimal`: combines those two choices.

Affinity minibatch defaults to the held-out-validated value 1024. Processing
retains the published minibatch 512. Use `--affinity-minibatch-size` or
`--processing-minibatch-size` only for a deliberate experiment.

Affinity worker packing defaults to `--affinity-max-workers-per-gpu auto`. The
training command estimates the complete per-worker working set from the model,
data, configured batch, and detected memory. Pin an integer only after measuring
a known machine; explicit values bypass automatic packing decisions.

## Evaluation and figures

Evaluation covers affinity, processing, and presentation. The workflow writes
component metrics, `release_summary.csv`, `release_summary.md`, individual
plots, and `plots/model_comparison_figures.pdf`. Its default baseline is the
explicit pre-2.3 public release, `public:2.2.0`; use `--compare-baseline public`
to follow the currently configured release or provide another run
directory/version.

On Brev, comparison and diagnostic plotting run on the GPU instance before
synchronization. This avoids repeating release-scale inference on a laptop.

Broader paper figures can use saved prediction tables or score caches through
`--paper-figures-scores-dir` and the explicit
`--paper-figures-*-predictions` options. Local licensed predictors may be
prepared while remote training runs with `--paper-figures-prepare-command`;
their inputs remain on the control machine and render after remote artifacts
arrive.

See the [evaluation guide](../../docs/evaluation.md) for the canonical output
map, saved-prediction schema, score orientation, and external-predictor adapter.
Run `scripts/release/retrain_evaluate_deploy.sh --help` for the complete release option
list.

## Package and deploy models

Package a completed run without uploading it:

```shell
scripts/release/deploy_trained_models.sh \
    --run-dir /path/to/release-run \
    --release 2.3.0 \
    --github-release 2.3.0 \
    --mode package-only
```

The script writes archives, `SHA256SUMS`, and a `downloads.yml` snippet under
`<run-dir>/release-assets/` by default.

- `--mode draft` uploads to a draft GitHub release.
- `--mode publish` uploads only after the GitHub release exists; it does not
  publish that release because publication also triggers package workflows.

Direct deployment packages `no_flank` and `with_flanks` by default. Include
`short_flanks` only when it belongs to the current release. The end-to-end
workflow forwards its exact trained variant set, so stale directories from an
older run are never packaged merely because they exist.

Pass `--presentation-only` for new single-source weight releases to package and
upload **only** `models_class1_presentation.<date>.tar.bz2` (eliminating
duplicate standalone affinity and processing tarballs) and emit `alias_of`
entries in the generated `downloads.yml` snippet pointing `models_class1_pan`
and `models_class1_processing` to the presentation bundle's embedded component
directories. Component weight SHA-256 parity checks still run before packaging.


`--mode dry-run` only validates and prints the plan. `--mode package-only`
builds local archives for loading and prediction checks. Exports include only
manifest-selected network weights and remove checkpoint-only manifest paths;
original training directories remain unchanged. Training tables and calibration
are retained, with manifest digests in `inference_export.json`.

When distributing already-trained weights from a different source version, pass
`--training-package-version` with their exact recorded version and
`--allow-artifact-source-mismatch`. The output `provenance.json` records both
training and packaging identities. Never rewrite model `info.txt` to pretend
that a stable packaging checkout trained the weights.

The generated downloads snippet contains the model entries only. When adding a
release to `mhcflurry/downloads.yml`, also retain the data and historical-model
bundles needed by supported commands. Publish the GitHub release only after its
code CI, archives, checksums and download metadata have been verified; the
publication event triggers the package upload to PyPI.

After editing `mhcflurry/downloads.yml`, confirm that every archive URL in the
catalogue resolves (one HEAD request per URL; needs network access):

```shell
python scripts/release/check_download_urls.py
```
