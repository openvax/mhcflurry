# Evaluate saved model runs

`mhcflurry eval saved-candidate` evaluates a completed training run without
retraining. Write its results to a new directory and preserve the source models,
training provenance, evaluator commit, and frozen holdout identities.

```shell
mhcflurry eval saved-candidate \
  --candidate /out/runs/COMPLETED_FULL_RUN \
  --exact-processing-run /out/runs/COMPLETED_EIGHT_NETWORK_RUN \
  --public-root /out/downloads/2.2.0 \
  --release-holdout-dir /out/inputs/release_holdout \
  --source-commit EVALUATOR_COMMIT \
  --out /out/runs/NEW_EVALUATION_RUN
```

`--exact-processing-run` supplies an optional historical-data processing replay;
omit it when evaluating only the full run. The replay is a separate condition,
not an exact-data retrain of the entire model.

The copied `candidate/presentation/models` bundle supplies the actual affinity
and processing components for the end-to-end comparison. Report the with-flanks
hybrid separately from an independently trained long-flank diagnostic ensemble.
No model is published by this evaluation command.

(comparable-cohorts)=
## Score every model on the same examples

Start with one set of positive and negative examples. If a row overlaps the
training data of any model in the comparison, remove it for all models.
Save the remaining row IDs, counts, and hashes so another run can use the
same examples. If an external model’s training records are incomplete,
report which overlaps you could check.

Processing-specific evaluation uses sample/length/affinity-matched risk sets.
End-to-end presentation uses its separately frozen presentation cohort. Do not
average their AP values or compare absolute AP across different prevalences.
See {doc}`evaluation` for matching, score orientation, saved tables, and figures.

Report AP, PPV@N and AUROC per patient, their equal-patient means, and paired
patient-bootstrap intervals for differences. Full-model gains do not establish
that each component improved. Repeated selection on a held-out cohort also
limits the interpretation of its intervals.

## Remote execution

The Modal launcher runs evaluation only. Set `SAVED_EVAL_RUN_ID`,
`SAVED_EVAL_CANDIDATE_RUN`, `SAVED_EVAL_SOURCE_COMMIT` and
`SAVED_EVAL_SOURCE_SHA256`. Upload the source archive to
`/inputs/$SAVED_EVAL_RUN_ID/source.tar.gz` on the `mhcflurry-230-final-weights`
volume. From a clean extraction, use `runplz>=5.35.1,<6`
(`pip install "mhcflurry[cloud]"`) and a fresh local directory for each submission.

```shell
runplz modal --detach scripts/training/launch_saved_candidate_evaluation_modal.py \
  --outputs-dir /path/to/local/evaluation
runplz status --outputs-dir /path/to/local/evaluation
runplz collect --outputs-dir /path/to/local/evaluation
```

For live logs, use the `modal app logs` command printed by `runplz status`.
After success, `runplz collect` retrieves `modal-volume-receipt.json`. The
launcher mounts the volume at `/out`, so the receipt's container path
`/out/runs/$SAVED_EVAL_RUN_ID` corresponds to `/runs/$SAVED_EVAL_RUN_ID` on
the volume. Download that directory with `modal volume get`, check provenance,
then use `mhcflurry train snapshot-experiment` to preserve a hashed snapshot.
