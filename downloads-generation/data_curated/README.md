# Combined training data

This historical generator combines affinity and mass-spectrometry training data.
The installed snapshot is identified by `mhcflurry downloads info data_curated`;
its contents depend on the selected catalogue release. Sources include an [IEDB](http://www.iedb.org/home_v3.php) export as well as the data from [Kim 2014](http://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-15-241), as well as a number of other sources.

To generate this download run:

```
pip install -r requirements.txt  # for the first time you generate this download
./GENERATE.sh
```

## Allele specificity & intentional curation drops

`curate.py` normalizes every training allele through
`mhcflurry.common.normalize_sequence_resolved_allele_name` (backed by
`mhcgnomes`) and logs dropped rows by category (`serotype`, `coarse_gene`,
`coarse_class_or_haplotype`, `class2_or_nonclassical`, `missing`,
`unparseable`):

- **Serotype-level rows** (e.g. `HLA-A2`, `HLA-B7`, `HLA-B27`) are
  intentionally dropped during curation rather than expanded into
  per-member-allele training rows. A serotype can span dozens of distinct
  binding grooves (e.g. `HLA-A2` has 47 member alleles), so duplicating a
  single measurement across all members injects weak-label noise while
  contributing only ~0.3% of raw IEDB class-I rows. Serotype queries are
  instead supported at prediction time via `--expand-serotypes` /
  `mhcflurry.common.expand_serotype`.
- **Coarse gene-, class-, and haplotype-level rows** (e.g. `RT1-A`, `Mamu-E`,
  `H2-D`, `H2-K`, `HLA class I`, `ELA-A1`, and one-field HLA groups such as
  `HLA-A*02`) are intentionally dropped because they do not identify a unique
  MHC binding-groove sequence. In the 2023 curated snapshot (`994,948` rows),
  all 12 previously missing specific alleles (`6,501 / 6,501` rows) are
  recovered via `mhcgnomes>=3.102.0` and `mhcseqs>=2.28.0`, leaving only 4
  coarse gene-level labels (`RT1-A`, `Mamu-E`, `H2-D`, `H2-K`; `162` rows).
