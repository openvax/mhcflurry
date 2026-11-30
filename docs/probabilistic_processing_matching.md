(processing-negative-matching)=
# How MHCflurry chooses negative examples for processing models

A hit is a peptide observed in a sample. For each hit, MHCflurry selects
comparison peptides, called negatives. A negative can occur only once
in that sample, even if its sequence appears in several source proteins.
It can be used again in a different sample with a different MHC.

(matching-contract)=
## Which negatives can match a hit?

A candidate must come from the same sample and have the same peptide length
as the hit. Their predicted binding affinities must also be close: the
allowed gap on the log10 scale (the *caliper*) is at most 0.25.

Eligible negatives from the same source protein are preferred. Matching draws
uniformly from the currently available eligible preferred pool, then from the
remaining sample/length pool, with a seeded random assignment order.

Augmenting paths repair competing assignments so an early draw cannot make a
feasible pool appear insufficient. This is randomized sequential matching;
it does not sample uniformly from all possible complete matchings. If no complete
assignment exists, preparation saves the failure and expands the scored pool.
It never reuses negatives, widens the caliper, or drops hits to finish.

The saved matches record the affinity model, the matching policy
(`sample-length-affinity-random-without-replacement-v2`), the random seed,
the caliper, and the number of negatives per hit. Resuming a run checks
these settings. See {doc}`processing_preparation_acceleration` for the files
to keep.

## Interpretation and evaluation

The original [MHCflurry processing model](https://doi.org/10.1016/j.cels.2020.06.010)
used strong-binder filtering. Affinity matching instead controls predicted binding
more locally. Neither procedure guarantees removal of every binding-associated
signal, nor turns presentation labels into direct measurements of processing.

Training defaults to one matched negative per hit. Processing-specific evaluation
can use the same matcher at another ratio. The public release presentation
benchmark has its own frozen negative cohort; this matcher does not redefine it.
Every comparator in a comparison must receive identical saved rows and labels.
AP values from different negative policies or ratios are not directly comparable.

## Validation

Regression tests cover uniqueness within samples, reuse across samples, seeded
reproducibility, caliper boundaries, matching feasibility against independent
small-graph solutions, metadata validation and adaptive expansion. These checks
establish the sampler's contract, not improved trained-model accuracy. Changes to
the training policy require separate held-out component and full-model evaluation.
