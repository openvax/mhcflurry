# Release workflows

Maintainer tools for retraining, evaluating, synchronizing, packaging, and
publishing model artifacts. Prediction users do not need these scripts.

Run these workflows from a clean source checkout containing `scripts/`, with
MHCflurry and the chosen backend dependencies installed. A wheel-only
installation provides prediction and low-level training commands, but not these
repository orchestration scripts.

## End-to-end workflow

Use the public command rather than invoking the orchestration shell script
directly:

```shell
MHCFLURRY_RELEASE_RECIPE=final-2.3.0-candidate-v2 \
mhcflurry train pan-allele-release \
    --run-dir /path/to/release-run \
    --release 2.3.0 \
    --backend local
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

The command delegates process orchestration to
`retrain_evaluate_deploy.sh`. That script remains internal because it owns shell
training stages, traps, remote lifecycle, telemetry, and artifact
synchronization.

## Choose a backend

| Backend | Use it when | Required options |
|---|---|---|
| `local` | The current machine has the required compute and storage. | None beyond the common arguments. |
| `brev-existing` | A named Brev instance already exists. | `--brev-instance NAME` |
| `brev-provision` | The workflow should select or create a Brev instance. | None; the name and shape can be automatic. |
| `ssh` | Training should run in a specific remote checkout. | `--remote`, `--remote-repo`, `--remote-run-dir` |

SSH authentication comes from the local `ssh` and `rsync` configuration. Before
training, the workflow verifies the remote commit and tracked worktree so model
provenance cannot be stamped from a different checkout.

By default every remote backend synchronizes its outputs before local
evaluation, plotting, or deployment. `--no-sync-remote-output` is an explicit
training-only mode: combine it with `--skip-eval --skip-plots` and leave
deployment disabled. SSH runs validate the completed models on the remote host
before returning success, and the Brev launcher performs the same artifact-only
validation inside the remote job. This mode therefore does not depend on
nonexistent local `info.txt` files. For Brev, deletion and
delete-on-stop-failure cleanup are rejected because the instance disk holds the
only artifact copy.

## Brev selection, synchronization, and cleanup

Install `runplz==5.0.0` in the environment that runs the Brev launcher.
The release script checks the version in the interpreter selected by the
`runplz` executable. The remote image uses the same version.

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
Run `mhcflurry train pan-allele-release --help` for the complete release option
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
