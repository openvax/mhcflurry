(affinity-checkpoint-comparison)=
# Compare final weights with the weights at lowest validation loss

A checkpoint is a copy of a model’s weights saved during training. The
final training step and the step with the lowest validation loss can produce
different weights. To keep both for each affinity model, pass
`--save-all-checkpoints` to `mhcflurry class1-train-pan-allele-models`.

The training manifest lists the weight files under `checkpoints/terminal/`
and `checkpoints/best/`. The `restore_best_weights` setting determines which
weights the predictor uses by default.

To create a predictor from the lowest-loss checkpoints, run:

```shell
mhcflurry train materialize-affinity-checkpoint \
    --models-dir models.unselected.combined \
    --policy best \
    --out-models-dir models.unselected.best
```

The command records which checkpoints it used and their hashes. It drops the
old calibration and optimization metadata and reports an error if a requested
checkpoint is missing. Repeat model selection and calibration, then compare
the two predictors on the same examples.

Training runs keep both sets of files when you save, resume, or use multiple
workers. A release download contains only the selected weights. Keep the
training directory if you want to try a different checkpoint later.

The released 2.3.0 affinity ensemble uses the final checkpoints.
