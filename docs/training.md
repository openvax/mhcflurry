# Training models

Train a model when you have new measurements, need a controlled experiment, or
are preparing a release. Always evaluate a trained ensemble on held-out data
before using it for scientific conclusions.

## Choose a workflow

One or a few well-covered alleles
: Run `mhcflurry class1-train-allele-specific-models`.

Measurements spanning many alleles
: Run `mhcflurry class1-train-pan-allele-models`.

Full retrain, selection, calibration, and evaluation
: Run `scripts/release/retrain_evaluate_deploy.sh` from a source checkout
  (use `mhcflurry train cloud-backends` to inspect available local, SSH,
  cloud, and Slurm backends).

The low-level commands fit candidate models. Production ensembles also require
model selection and percentile calibration; use the release workflow when you
need the complete pipeline.

The release workflow and the `mhcflurry train` data-preparation/sweep wrappers
require a source checkout containing `scripts/`. Run them from the checkout root
or use an editable install of that checkout. The low-level `mhcflurry
class1-train-*` commands are included in the installed Python package.

## Small allele-specific example

Fetch the curated example data:

```shell
mhcflurry downloads fetch data_curated
```

This example trains four models with the same architecture. The YAML list
contains one configuration, and `n_models: 4` sets how many models to fit.
The released ensemble was selected from a larger set of candidates.

```yaml
- activation: tanh
  dropout_probability: 0.0
  early_stopping: true
  layer_sizes: [8]
  locally_connected_layers: []
  loss: custom:mse_with_inequalities
  max_epochs: 500
  minibatch_size: 16384
  n_models: 4
  output_activation: sigmoid
  patience: 20
  peptide_amino_acid_encoding: BLOSUM62
  random_negative_affinity_max: 50000.0
  random_negative_affinity_min: 20000.0
  random_negative_constant: 25
  random_negative_rate: 0.0
  validation_split: 0.1
```

Save it as `hyperparameters.yaml`, then run:

```shell
mhcflurry class1-train-allele-specific-models \
    --data "$(mhcflurry downloads path data_curated)/curated_training_data.csv.bz2" \
    --hyperparameters hyperparameters.yaml \
    --allele 'HLA-A*02:01' \
    --min-measurements-per-allele 75 \
    --out-models-dir models
```

The output directory is a complete predictor. Keep its manifest, metadata, and
weights together; pass the directory to prediction commands with `--models`.

## Prepare training data

Affinity training tables use one row per measurement. Allele-specific training
requires `allele`, `peptide`, `measurement_value`, and `measurement_type`.
Use `measurement_type` to identify quantitative or qualitative measurements.
The optional `measurement_inequality` column records `=`, `<`, or `>`; if the
column is omitted, all measurements are treated as equalities.

Alleles must be sequence-resolved MHC class I names. Allele-specific training
does not require a pseudosequence table unless the hyperparameters enable
cross-allele pretraining with `pretrain_min_points`.

The curated data used in the example and for released models is the
`data_curated` download bundle. Use `mhcflurry downloads path data_curated` to
locate it.

## Pan-allele training

Pan-allele training additionally needs an allele pseudosequence table and a
model-selection step. Each training allele must resolve to a key in that table;
rows for alleles without a matching pseudosequence are excluded. Start with
the command help and the maintained training recipes rather than copying
individual flags from an old run:

```shell
mhcflurry class1-train-pan-allele-models --help
mhcflurry train cloud-backends
scripts/release/retrain_evaluate_deploy.sh --help
```

## Release workflow and cloud/HPC backends

The release workflow (`scripts/release/retrain_evaluate_deploy.sh`) runs
locally, over SSH, on an HPC Slurm cluster, or on provisioned cloud GPUs
(Brev, Google Cloud Compute Engine, AWS EC2, and Modal) via `runplz>=5.35.1,<6`.
Install optional cloud support with `pip install "mhcflurry[cloud]"`.

- Read a live or synchronized run with
  `mhcflurry training-status --run-dir RUN_DIR`. Add `--json` for automation.
  The [release guide](https://github.com/openvax/mhcflurry/blob/master/scripts/release/README.md#monitor-a-release)
  covers SSH, Brev, GPU metrics and interpretation of the ETA.
- Inspect backend readiness and auth prerequisites offline:
  `mhcflurry train cloud-backends` (add `--verify-network` for bounded CLI/tool
  checks) or `runplz doctor`.
- Preview placement and generated commands without launching compute:
  pass `--dry-run` to `scripts/release/retrain_evaluate_deploy.sh` or run
  `runplz plan <backend> scripts/training/launch_pan_allele_training_remote.py --json`.
- Live runs on provisioned cloud backends (`brev-provision`, `gcp`, `aws`,
  `modal`) require explicit opt-in via `--confirm-provision` so multi-GPU
  cloud spend is never accidental.
- Detached submission (`--detach` on `gcp`, `modal`, and `slurm`) uses native
  `runplz status`, `runplz tail -f`, and `runplz collect` to produce the same
  local run directory consumed by evaluation, plotting, optional GCS archiving
  (`--archive-bucket`), and deployment validation.

Leave worker counts, GPU packing, DataLoader workers, and prediction batches on
`auto` initially. See {doc}`configuration` before pinning resource values,
[scripts/release/README.md](https://github.com/openvax/mhcflurry/blob/master/scripts/release/README.md)
for backend examples and credential setup, and the
[maintained training scripts](https://github.com/openvax/mhcflurry/tree/master/scripts/training)
for the current release recipe.

## Evaluate before use

Run `mhcflurry eval compare-models` against a public baseline and inspect the
summary metrics and plots. Prediction-affecting changes need held-out evidence,
not only a successful unit-test run. See {doc}`evaluation` for the evaluation
workflow.

Refit calibration after changing an ensemble's members or weights. The release
workflow handles affinity and presentation; standalone processing calibration
is explicit. See {doc}`shared_percent_rank_transforms` for reference requirements
and preserving previous calibrations for comparisons.

(processing-training-data)=

## Antigen-processing training data

`mhcflurry train processing-data` needs a source checkout, like the release
workflow.

New processing training and model selection require affinity/length-matched
hit/decoy risk sets. Generate them with the maintained command:

```shell
mhcflurry train processing-data \
    --hits hits_with_tpm.csv.bz2 \
    --affinity-predictor PUBLIC_AFFINITY/models.combined \
    --proteome-reference-csv uniprot_proteins.csv.bz2 \
    --exclude-samples-file RELEASE_HOLDOUT/processing_samples.csv \
    --negative-policy matched --decoys-per-hit 1 \
    --max-affinity-distance 0.25 --ppv-multiplier 100 \
    --random-seed 42 --out processing_train.csv
mhcflurry train validate-processing-data --data processing_train.csv
```

How the negatives are matched:

- The frozen reference affinity predictor is independent of the newly trained
  affinity candidate.
- Each negative has the same sample and peptide length as its hit and differs
  by at most 0.25 log10 predicted-affinity units. Same-protein matches are
  preferred.
- If the scored candidate pool is insufficient, generation fails. Increase the
  pool multiplier in a fresh experiment rather than dropping hits or using
  unmatched fallback peptides.

Keep `processing_train.csv.matching/` alongside the final table. It holds the
reference and input fingerprints, the scored candidate pools, matching
diagnostics, and any failure records. The table itself retains risk-set and
source identities and matching metadata.

Training and selection default to `--processing-data-policy matched`, including
resume validation. Inner early stopping keeps whole samples together so reused
decoys do not leak across its split.

Pass `--processing-data-policy legacy` only to replay historical exact data;
reproducing the old generator also needs
`--negative-policy legacy-top-binders`. The `exact-public-processing` workflow
sets the legacy policy explicitly. A matched-data retrain is not an
exact-public-data comparison.

### Comparing training and evaluation prevalence

Processing evaluation uses the same matching algorithm with ten decoys per hit,
while training uses one decoy per hit to stay balanced. These two prevalences
do not give directly comparable AUPRC values.

Evaluation saves both the full benchmark prediction table, for external joins,
and the matched risk-set predictions used for metrics. Historical random-decoy
evaluation requires `--processing-negative-policy random-diagnostic`, and its
plotting requires `--allow-legacy-processing-plots`.

Affinity regression and end-to-end presentation keep their separate objectives
and cohorts, so matched processing results are not plotted on their
absolute-performance axes.
