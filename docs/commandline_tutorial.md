(commandline_tutorial)=

# Command-line tutorial

(downloading)=
(downloading-models)=

## Download models

Download the presentation bundle, which includes the binding-affinity and
antigen-processing components:

```shell
$ mhcflurry downloads fetch models_class1_presentation
```

Downloads are stored outside the Python package in a platform-specific data
directory. Use `info` to list available bundles and `path` to locate one:

```{command-output} mhcflurry downloads path models_class1_presentation
:nostderr:
```

See {doc}`model_downloads` to browse releases and select historical weights
with `--model-release`.

(predict-peptides)=
## Score peptides from a CSV

Each row tells `mhcflurry predict` which peptide to score and which MHC
alleles to test it against. If you know the amino acids immediately before and after the
peptide in its source protein, include them in `n_flank` and `c_flank`.
The example file contains two peptides from the proteins in [example.fasta](example.fasta).

```{literalinclude} /example-peptides.csv
:language: text
```

Flanks are used by default when both columns are provided:

```{command-output} mhcflurry predict example-peptides.csv --out /tmp/predictions.csv
:nostderr:
```

```{command-output} cat /tmp/predictions.csv
```

To compare the same rows without flanks:

```shell
mhcflurry predict example-peptides.csv --no-flanking --out predictions-no-flanks.csv
```

When context is unavailable, omit the flank columns or supply peptide arguments:

```shell
mhcflurry predict --alleles HLA-A0201 HLA-A0301 --peptides SIINFEKL SIINFEKD --out predictions.csv
```

| Output | Interpretation |
|---|---|
| `mhcflurry_affinity` | Predicted nM affinity; lower is stronger. |
| `mhcflurry_affinity_percentile` | Allele-specific rank from 0–100; lower is stronger. |
| `mhcflurry_processing_score` | Allele-independent processing score; higher is stronger. |
| `mhcflurry_presentation_score` | Combined binding and processing score; higher is stronger. |

Affinity thresholds of 500 nM or 2nd percentile are common screening choices.
Presentation scores are useful for ranking candidates, but there is no
universal presentation-score threshold.

Allele names are parsed as sequence-resolved MHC class I alleles. Invalid,
ambiguous, class-II, pseudogene, null, or unsupported names produce a specific
error. Add `--no-throw` when processing mixed-quality tables to keep those rows
with `NaN` predictions instead.

(allele-input-semantics)=

### MHC alleles and samples

MHCflurry treats each allele argument or CSV cell as one query. Delimiters
inside a query (`;`, `,`, or whitespace) combine alleles into one MHC allele set;
separate command-line arguments remain separate queries. In the examples
below, P1 and P2 stand for two peptide sequences.

| Input | Meaning |
|---|---|
| `--alleles A0201 A0301 --peptides P1 P2` | Four independent allele–peptide rows. |
| `--alleles 'A0201;A0301' --peptides P1 P2` | Two rows, one per peptide. Each peptide is scored against both alleles. |
| CSV rows `P1,A0201` and `P1,A0301` | Two independent rows. |
| CSV row `P1,A0201;A0301` | One row for P1, scored against both alleles. |

For each peptide, `mhcflurry_best_allele` identifies the allele in the set
with the lowest predicted binding affinity in nM (IC50). The Python result
calls this column `best_allele`.

`mhcflurry predict-scan` uses the same rule: each `--alleles` argument names
one sample. A quoted comma-separated panel is scored as one group and reports
the best allele across that group; separate arguments keep per-allele or
per-sample results. A large population panel is therefore not the same thing
as one person's MHC allele set.

For CSV prediction, optional `n_flank` and `c_flank` columns provide source
protein context for cleavage prediction. See the
{ref}`command reference <ref-mhcflurry-predict>` for the complete input schema.

### Serotype queries (opt-in)

By default, MHCflurry requires sequence-resolved alleles (such as `HLA-A*02:01`)
and rejects ambiguous serotype designations (such as `HLA-A2` or `HLA-B7`). To
expand a class-I serotype into its supported member alleles and pool across
members, pass `--expand-serotypes` (optionally with `--max-serotype-members N`
or, with `--affinity-only`, `--serotype-pooling {min,mean,max}`):

```shell
$ mhcflurry predict --alleles HLA-A2 --peptides SIINFEKL NLVPMVATV --expand-serotypes
```

In Python, pass `expand_serotypes=True` to `Class1PresentationPredictor.predict`,
`predict_affinity`, or `predict_sequences`, or call
`mhcflurry.common.expand_serotype("HLA-A2")` directly.


## Scanning protein sequences for predicted MHC I ligands

Use `mhcflurry predict-scan` to score peptide windows in a protein sequence.
By default:

- Peptide lengths are 8–11 amino acids; set `--peptide-lengths` to change them.
- The output keeps rows with affinity percentile at most 2. Use `--results-all`
  to return every scored window, or `--threshold-*` to choose a different
  filter.
- N/C source-protein flanks are supplied automatically; use `--no-flanking` for
  predictions without that context.

`example.fasta` contains two short sequences:

```{literalinclude} /example.fasta
```

This invocation keeps peptides with predicted affinity at most 100 nM:

```shell
$ mhcflurry predict-scan example.fasta \
    --alleles 'HLA-A*02:01' \
    --threshold-affinity 100
```

See the {ref}`command reference <ref-mhcflurry-predict-scan>` for FASTA/CSV
input, presentation-score filtering, peptide lengths, and output options.


(cli-next-steps)=

## Next steps

- {doc}`model_downloads` shows how to select other weight releases, including
  the older allele-specific models.
- {doc}`training` and {doc}`evaluation` cover fitting custom models and
  comparing them with the released ones.
- {doc}`configuration` covers prediction batch sizes, hardware autosizing, and
  reproducibility.
- {doc}`commandline_tools` is the full command and option reference.
