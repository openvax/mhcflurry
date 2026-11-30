(maintainer-workflows)=
# Maintainer guides

## Where to start a change

**Prediction results changed.** Run the released and candidate code on the same
weights and inputs. Start with the [prediction regression tests][baseline].
For an intended score change, compare the two versions on held-out data.

**A training run failed.** Reproduce one fold with the same training command.
For unexpected worker counts or memory use, open the run’s
`sizing-<workload>.json`. See {ref}`sizing-launch-report` for the fields to check.

**Planning a retrain?** Pin the data, folds, and recipe, then change one of
them. The [roadmap](https://github.com/openvax/mhcflurry/issues/287) tracks
2.x retrains and proposals for new 3.x models.

(contributing-and-verification)=
## Working on the code

Start with the [contribution guide](https://github.com/openvax/mhcflurry/blob/master/CONTRIBUTING.md).
Use {doc}`testing` to choose a test suite and {doc}`development` for shared
helpers and compatibility shims. See {doc}`orchestrator` for training workers
and {doc}`auto_sizing_audit` for GPU memory and worker counts.

## Training and model releases

- [Training pipeline](https://github.com/openvax/mhcflurry/tree/master/scripts/training)
- [Release, synchronization, and deployment](https://github.com/openvax/mhcflurry/tree/master/scripts/release)
- [Generated model and data bundles](https://github.com/openvax/mhcflurry/tree/master/downloads-generation)
- {doc}`release_training_recipe` records the data and component settings used
  for the published 2.3.0 weights.
- {doc}`release_neural_hyperparameter_audit` explains framework equations and compatibility choices.
- {doc}`final_230_candidate_experiment` reruns the recorded 2.3.0 recipe from a
  clean checkout. A new fit need not reproduce the original training
  trajectory.

To see the options for a model release, run:

```shell
mhcflurry train pan-allele-release --help
```

It coordinates training, evaluation, plots, remote artifact synchronization,
and optional deployment. Deployment is never enabled by default.

## Training internals

- {doc}`affinity_dual_checkpoint_workflow` covers `--save-all-checkpoints` and
  comparing terminal against minimum-validation-loss weights.
- {doc}`processing_preparation_acceleration` describes how `mhcflurry train
  processing-data` builds affinity-matched negatives with resumable artifacts.
- {doc}`probabilistic_processing_matching` specifies the seeded
  without-replacement negative-matching contract.
- {doc}`presentation_percentile_calibration` documents the shared
  `CompactPercentRankTransform` budget for presentation calibration.
- {doc}`saved_candidate_evaluation` evaluates a completed training run with
  `mhcflurry eval saved-candidate`, without retraining.

```{toctree}
:maxdepth: 1
:hidden:

orchestrator
auto_sizing_audit
release_training_recipe
release_neural_hyperparameter_audit
final_230_candidate_experiment
affinity_dual_checkpoint_workflow
processing_preparation_acceleration
probabilistic_processing_matching
presentation_percentile_calibration
saved_candidate_evaluation
```

## Experiment notes

The [experiment notes](https://github.com/openvax/mhcflurry/tree/master/notes) cover
cleavage-boundary models, kernel widths, processing settings, and the public-data replay.

[baseline]: https://github.com/openvax/mhcflurry/blob/master/test/test_torch_baseline_regression.py
