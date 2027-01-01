# MHCflurry 2.6 data refresh plan

The question in [#655](https://github.com/openvax/mhcflurry/issues/655)
is whether updating the evidence improves the existing class I models.
Keep 2.3.0 as the installed default while the comparison is pending.
This is a study plan. No new dataset or model has been qualified.

## Freeze the comparison

Use two arms with the [2.3.0 recipe](https://github.com/openvax/mhcflurry/blob/2.3.0/scripts/training/final_230_candidate_v2_recipe.json).
Replay the archived inputs as the control. Refresh only the same evidence
types from a pinned Hitlist generation, with a separately versioned
supplement for verified legacy observations missing upstream. Evaluate
the installed 2.3.0 bundle on the same held-out rows as a third reference.
Keep the software, recipe, architecture, optimization, resource budget,
folds on shared records and seed pairs fixed across the two fits.

Before booking compute, the release owner records the comparison in the
experiment log with the frozen inputs, paired seeds, maximum cost,
stop rules, evaluation populations and numerical acceptance margins.
A public CI corpus is useful for testing joins. It cannot substitute for a
qualified training snapshot.

## Reconcile the inputs first

The [December audit](https://github.com/openvax/mhcflurry/issues/655)
compared 811,134 released affinity rows against Hitlist v11. A matching
peptide and allele only identifies a candidate match. The following counts
are historical review queues with different denominators.

| Queue | Audit finding | Evidence needed to resolve it |
| --- | --- | --- |
| Kim 2014 | 51,626 of 52,775 rows lacked a matching binding pair | Trace the original file, IEDB precedence, measurement and reuse rights. |
| SysteMHC Atlas | 25,378 of 33,596 assigned pairs lacked an MS match | Distinguish assignments from observed single-allele restrictions. Link reanalyses to their original acquisitions. |
| IEDB | 390 qualitative and 11 quantitative affinity rows lacked a matching pair | Recover raw calls and censoring. Account separately for the 2,117 unmatched IEDB MS rows and 101 other monoallelic rows. |
| Processing | 1,016 of 199,696 positive rows lacked the original flanking context, including 74 with no mapping | Check the reference and selected mapping. Count a hit once across alternative mappings. Track generated negatives separately. |
| Presentation | 41,100 of 176,440 eligible study–peptide pairs lacked a same-study match before sampling | Recover the sampled fit table from the run archive. Check PMIDs 27869121, 27841757 and 24616531 and link reanalysis 28832583 to the original studies. |

If the sampled fit table cannot be recovered, label the presentation
control a reconstruction and report that limitation. Do not turn the
pre-sampling difference into a count of lost fit rows.

Maintain a ledger with one decision per observation and stable links to
both source records. Record source version, original and reanalysis study,
sample, donor, specimen, observation and contributor IDs, restriction
evidence, endpoint, raw value and unit, inequality, qualitative call,
input digest, rights, decision and reason. Count retained, changed,
duplicate, excluded, unresolved and added observations by source, allele
and sample. Reconcile each input count back to its ledger. Mark missing
lineage explicitly. Block unresolved observations from admission and
resolve or justify every exclusion before freezing the supplement.

## Require a verified adapter

[Hitlist's training exporter](https://github.com/pirl-unc/hitlist/blob/7a61e94b2e9f5ab52cb3a8c8f3aeca3d0d59ecfb/hitlist/training_corpus.py)
writes schema 2. The [existing MHCflurry adapter](../../mhcflurry/hitlist_adapter.py)
expects the schema 1 training, identities, contributors and lineage files.
Changing the schema constant would leave those joins unverified.

1. Run Hitlist's `verify_training_corpus` on an immutable export. Record
   manifest hash, generation, producer versions, effective filters, freshness,
   table digests, sizes, counts and exclusions. Verify contributor and raw
   qualitative links against the same source generation. Reject mixed inputs.
2. Normalize schema 2 into the existing task adapters. Keep IC50, KD,
   approximate KD endpoints, EC50 and qualitative evidence distinguishable.
   Preserve the legacy restriction reassignment policy and keep monoallelic,
   inferred and multiallelic evidence separate. Keep complete sample genotypes.
   Exclude stability, bulk, perturbation and direct processing assays from
   this comparison.
3. Resolve identities with mhcgnomes and check pseudosequence coverage.
   Pin expression, mappings, reference proteome, teacher predictions and
   independent affinity reference. Record mapping choices, changed flanks
   and the parent records and seeds of generated negatives.
4. Add an explicit input selection to the full and affinity release scripts.
   Use one frozen input manifest for holdout construction, all fit tables,
   validation and provenance. Retain the legacy replay. Test corrupt hashes,
   missing parents, duplicate reanalyses, incomplete lineage and row
   conservation on small fixtures before a bounded end-to-end verification.

## Decide before fitting

Protect PMID 31154438 and study aliases, previous benchmarks and an
independent confirmation study across all stages, including selection and
calibration. Freeze folds and audit peptide, peptide–MHC, observation,
experiment, donor and specimen overlap. Stop on prohibited overlap, an
unexplained row imbalance, unqualified sources or a budget breach.
Report unknown independence separately.

Preregister the primary macro average precision contrast, the definition
of N for precision among the top N predictions, the uncertainty procedure,
and allowed regression margins for each component and subgroup. Archive
partitions, all fit tables, calibration inputs, paired per-seed results
and breakdowns by allele, sample and length. Compare the refresh against
both controls on identical rows. Require the preregistered criteria,
installed-model checks and maintainer review before changing a default.
Keep the data release and Python package release independent.
