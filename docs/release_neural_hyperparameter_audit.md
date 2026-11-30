(neural-training-semantics)=
# How PyTorch training differs from Keras

MHCflurry 2.3.0 trains models in PyTorch and reads historical weights trained
in Keras. The same optimizer or initializer name can refer to different
equations in the two frameworks. For the settings used in the released
models, see {doc}`release_training_recipe`. For their scores on the same
evaluation data, see {doc}`release_model_evaluation`.

(framework-semantic-discrepancies-found)=
## Which differences affect the 2.3.0 models?

**Initialization.** Earlier processing code used PyTorch’s Kaiming initialization
and random biases. Each generated processing recipe now specifies its
initializer. For affinity models, LSUV can measure the layer output before or
after activation. The historical Keras setting uses the activated output.
The 2.3.0 affinity recipe uses the output before activation.

**Optimizers.** PyTorch RMSprop adds epsilon outside the square root. The
Keras-compatible implementation adds it inside. PyTorch and Keras Adam also
place epsilon differently relative to bias correction. Each model saves its
optimizer choice. The released affinity and short-flank processing models use
native RMSprop. The no-flank and boundary processing models use
Keras-compatible Adam. [PyTorch RMSprop](https://docs.pytorch.org/docs/stable/generated/torch.optim.RMSprop.html)
· [Keras RMSprop](https://keras.io/api/optimizers/rmsprop/)
· [Adam paper](https://arxiv.org/abs/1412.6980)

**Validation split.** Both trainers now split at `floor(N * (1 - split))`,
as Keras does. Rounding the validation count with `floor(N * split)` could
put one row on the other side of the split.

**Batch size and precision.** The compatibility affinity generator defaults
to a minibatch of 128. The released recipe uses 1,024, eager execution, and
`highest` float32 matmul precision. Release training stops if automatic
sizing would shrink the minibatch. Keep the generated hyperparameter YAML
with the run.

**Comparing retrains.** MHCflurry records a master seed and derives per-fit
seeds. Frameworks still differ in shuffling, dropout, reduction order, and
GPU kernels. Compare performance on the same held-out data. Parity tests
cover device-side encoding, compact batches, validation batching, lazy
proteome sampling, and prediction chunking.

## Settings outside the release recipe

- `KerasBatchNorm1d` uses population variance for the running variance.
  PyTorch’s native layer uses an unbiased estimate.
- The Xavier initializer for `LocallyConnected1D` uses the Keras fan
  calculation for the `(output_length, flattened_input, filters)` layout.
- The Keras-compatible SGD default learning rate is 0.01. An unknown optimizer
  name raises an error.
- Keras Glorot and He *normal* initializers use variance-corrected truncated
  normals. Native PyTorch uses untruncated normals. This difference still
  matters for new models using those initializers. The release uses Glorot
  uniform, and loading saved weights skips initialization.
