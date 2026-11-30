# Processing data preparation

`mhcflurry train processing-data` prepares negative examples for training.
It draws candidate peptides, predicts their binding affinities, and matches
them to observed peptides using the rules in {doc}`probabilistic_processing_matching`.

(execution-and-saved-artifacts)=
## What gets saved if a run stops?

The command saves each round of scored candidates separately for each sample.
On restart it can reuse those rounds. CPU workers draw candidates while
one affinity predictor per process scores them. The default pipeline depth
is three. Set `--preparation-pipeline-depth 1` to run the stages in sequence.
The seed for each sample depends on the master seed and the sample ID, so
changing the scheduling preserves the same candidate draws.

`ProcessingProteome` encodes proteins once per worker. `ProteinWindows` keeps
sampled positions and peptide identities numeric; `NumericCandidatePool`
deduplicates scoring inputs before peptide/flank strings are materialized for
saved tables. `NumericSequences.aligned_tensor()` and
`Class1AffinityPredictor.predict_numeric(..., allele=...)` gather and align
inputs on CPU, MPS or CUDA. This strict, single-allele API uses the existing
networks and log-affinity ensemble aggregation. Sampling remains on the CPU.

If a sample has too few matches at a given peptide length, the command draws
more candidates of that length, up to the configured round limit. It marks a
sample complete once it has saved the matches and their checksums.

Use `--resume` for the same output or `--resume-matching-dir PRIOR.matching`
when creating a new output. Resume checks input/reference hashes, matching policy,
seed, observed rows and saved scores. It never silently reuses old assignments
from a different matching policy. The explicit `legacy-top-binders` recipe uses
the historical serial preparation path.

## Benchmarking

```bash
mhcflurry train benchmark-processing-preparation \
  --out benchmark.json --repeats 5 \
  --scored-pool sample.round-00.csv.bz2 \
  --scored-pool sample.round-01.csv.bz2
```

Supply all rounds needed for a feasible matching pool. Add
`--affinity-predictor /path/to/models.combined` to compare actual numeric/string
predictions and timings. Outputs record input and source hashes, runtime versions,
all timing repetitions and parity checks. Sampling inputs are synthetic; supplied
scored pools can be real. Inference timings exclude loading and initial staging.

`--baseline-matching-source /path/to/processing_matching.py` compares two
implementations of the **same matching policy** and requires exact assignment and
diagnostic equality. A nearest-neighbor matcher that reuses negatives is not an
appropriate parity baseline for the current without-replacement policy.

Component timings do not establish an end-to-end preparation speedup or a gain
in trained-model accuracy. The tests separately cover pipeline backpressure and
errors, resume integrity, matching invariants, and numeric/string prediction parity.
