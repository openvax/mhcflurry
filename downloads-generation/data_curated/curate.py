# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Filter and combine various peptide/MHC datasets to derive a composite training set,
optionally including eluted peptides identified by mass-spec.
"""
import sys
import os
import argparse

import pandas
import numpy

from mhcflurry.common import (
    classify_unusable_training_allele,
    normalize_allele_name,
    normalize_sequence_resolved_allele_name,
)
from mhcflurry.training_provenance import (
    PROVENANCE_COLUMN, annotate_sources, deduplicate_measurements,
)


def normalize_allele_name_or_return_unknown(s):
    if s is None or (isinstance(s, float) and numpy.isnan(s)):
        return "UNKNOWN"
    return normalize_allele_name(
        s,
        raise_on_error=False,
        default_value="UNKNOWN")


def normalize_training_allele_or_unknown(s):
    """Normalize a training allele to a sequence-resolved class-I allele.

    Ambiguous serotypes (e.g. ``HLA-A2``), coarse gene/class labels (e.g.
    ``RT1-A``, ``H2-K``, ``HLA class I``), and one-field HLA groups are
    intentionally mapped to ``"UNKNOWN"`` and dropped during curation rather
    than duplicated across member alleles (see openvax/mhcflurry#295).
    """
    if s is None or (isinstance(s, float) and numpy.isnan(s)):
        return "UNKNOWN"
    try:
        return normalize_sequence_resolved_allele_name(s)
    except ValueError:
        return "UNKNOWN"


def summarize_dropped_training_alleles(raw_alleles):
    """Group dropped training allele values by mhcgnomes drop reason.

    Returns a dict mapping reason string -> ``{"rows": int, "alleles": list[str]}``.
    """
    by_reason = {}
    for value in raw_alleles:
        reason = classify_unusable_training_allele(value) or "unparseable"
        entry = by_reason.setdefault(reason, {"rows": 0, "alleles": set()})
        entry["rows"] += 1
        entry["alleles"].add(str(value))
    return {
        reason: {
            "rows": info["rows"],
            "alleles": sorted(info["alleles"]),
        }
        for reason, info in sorted(by_reason.items())
    }


def log_dropped_training_alleles(raw_alleles, source_label):
    """Print a categorized summary of dropped training alleles."""
    summary = summarize_dropped_training_alleles(raw_alleles)
    if not summary:
        return summary
    total_rows = sum(info["rows"] for info in summary.values())
    print(
        "Dropping %d %s rows with non-specific or unusable allele labels:"
        % (total_rows, source_label)
    )
    for reason, info in summary.items():
        sample = ", ".join(info["alleles"][:25])
        suffix = (
            " ... (+%d more)" % (len(info["alleles"]) - 25)
            if len(info["alleles"]) > 25 else ""
        )
        print(
            "  [%s] %d rows across %d label(s): %s%s"
            % (reason, info["rows"], len(info["alleles"]), sample, suffix)
        )
    return summary


parser = argparse.ArgumentParser(usage=__doc__)

parser.add_argument(
    "--data-kim2014",
    action="append",
    default=[],
    help="Path to Kim 2014-style affinity data")
parser.add_argument(
    "--data-iedb",
    action="append",
    default=[],
    help="Path to IEDB-style affinity data (e.g. mhc_ligand_full.csv)")
parser.add_argument(
    "--data-additional-ms",
    action="append",
    default=[],
    help="Path to additional monoallelic mass spec hits")
parser.add_argument(
    "--data-systemhc-atlas",
    action="append",
    default=[],
    help="Path to systemhc-atlas-style mass-spec data")

parser.add_argument(
    "--out-csv",
    required=True,
    help="Combined result file")
parser.add_argument(
    "--out-affinity-csv",
    required=False,
    help="Result file")
parser.add_argument(
    "--out-mass-spec-csv",
    required=False,
    help="Result file")

# Note: the value assigned to "Positive" entries in the dict below is the
# default that will be used for mass spec hits when training the predictor.
# However, as of version 2.0.0 we are reassigning MS entries in the training
# script for the pan-allele predictor (see
# downloads-generation/models_class1_pan/GENERATE.sh where
# reassign_mass_spec_training_data.py is called). So you should look there to
# see what the current setting for this value is.
QUALITATIVE_TO_AFFINITY_AND_INEQUALITY = {
    "Negative": (5000.0, ">"),
    "Positive": (100.0, "<"),  # used for mass-spec hits but see note above
    "Positive-High": (100.0, "<"),
    "Positive-Intermediate": (1000.0, "<"),
    "Positive-Low": (5000.0, "<"),
}
QUALITATIVE_TO_AFFINITY = dict(
    (key, value[0]) for (key, value)
    in QUALITATIVE_TO_AFFINITY_AND_INEQUALITY.items())
QUALITATIVE_TO_INEQUALITY = dict(
    (key, value[1]) for (key, value)
    in QUALITATIVE_TO_AFFINITY_AND_INEQUALITY.items())


EXCLUDE_IEDB_ALLELES = [
    "HLA class I",
    "HLA class II",
]


def load_data_kim2014(filename):
    df = pandas.read_table(filename, dtype={"sample_id": str, "pmid": str, "assay_id": str})
    df = annotate_sources(df, filename, "kim2014", study_column="pmid",
                          sample_column="sample_id", assay_column="assay_id")
    print("Loaded kim2014 data: %s" % str(df.shape))
    df["measurement_source"] = "kim2014"
    df["measurement_kind"] = "affinity"
    df["measurement_value"] = df.meas
    df["measurement_type"] = (df.inequality == "=").map({
        True: "quantitative",
        False: "qualitative",
    })
    df["measurement_inequality"] = df.inequality
    df["original_allele"] = df.mhc
    df["peptide"] = df.sequence
    df["allele"] = df.mhc.map(normalize_training_allele_or_unknown)
    log_dropped_training_alleles(
        df.loc[df.allele == "UNKNOWN", "mhc"], "kim2014")
    df = df.loc[df.allele != "UNKNOWN"]

    print("Loaded kim2014 data: %s" % str(df.shape))
    return df


def load_data_systemhc_atlas(filename, min_probability=0.99):
    df = pandas.read_csv(filename, dtype={"sample_id": str, "pmid": str, "assay_id": str})
    df = annotate_sources(df, filename, "systemhc-atlas", study_column="pmid",
                          sample_column="sample_id", assay_column="assay_id")
    print("Loaded systemhc atlas data: %s" % str(df.shape))

    df["measurement_kind"] = "mass_spec"
    df["measurement_source"] = "systemhc-atlas"
    df["measurement_value"] = QUALITATIVE_TO_AFFINITY["Positive"]
    df["measurement_inequality"] = "<"
    df["measurement_type"] = "qualitative"
    df["original_allele"] = df.top_allele
    df["peptide"] = df.search_hit
    df["allele"] = df.top_allele.map(normalize_training_allele_or_unknown)
    log_dropped_training_alleles(
        df.loc[df.allele == "UNKNOWN", "top_allele"], "systemhc-atlas")
    df = df.loc[df.allele != "UNKNOWN"]
    print("Systemhc atlas data now: %s" % str(df.shape))

    print("Dropping data points with probability < %f" % min_probability)
    df = df.loc[df.prob >= min_probability]
    print("Systemhc atlas data now: %s" % str(df.shape))

    print("Removing duplicates")
    df = deduplicate_measurements(df, ["allele", "peptide"])
    print("Systemhc atlas data now: %s" % str(df.shape))

    return df


def load_data_iedb(iedb_csv, include_qualitative=True):
    iedb_df = pandas.read_csv(iedb_csv, skiprows=1, low_memory=False,
                            dtype={"PubMed ID": str, "Assay IRI": str, "sample_id": str})
    iedb_df = annotate_sources(iedb_df, iedb_csv, "iedb", study_column="PubMed ID",
                               sample_column="sample_id", assay_column="Assay IRI")
    print("Loaded iedb data: %s" % str(iedb_df.shape))

    print("Selecting only class I")
    iedb_df = iedb_df.loc[
        # Old naming:
        # iedb_df["MHC allele class"].str.strip().str.upper() == "I"
        # New names IEDB has adopted:
        iedb_df["Class"].str.strip().str.upper() == "I"
    ]
    print("New shape: %s" % str(iedb_df.shape))

    iedb_df["Allele Name"] = iedb_df["Name.6"]

    print("Dropping known unusable alleles")
    iedb_df = iedb_df.loc[
        ~iedb_df["Allele Name"].isin(EXCLUDE_IEDB_ALLELES)
    ]
    iedb_df = iedb_df.loc[
        (~iedb_df["Allele Name"].str.contains("mutant")) &
        (~iedb_df["Allele Name"].str.contains("CD1"))
    ]

    iedb_df["allele"] = iedb_df["Allele Name"].map(
        normalize_training_allele_or_unknown)
    log_dropped_training_alleles(
        iedb_df.loc[iedb_df.allele == "UNKNOWN", "Allele Name"], "iedb")
    iedb_df = iedb_df.loc[iedb_df.allele != "UNKNOWN"]

    print("IEDB measurements per allele:\n%s" % iedb_df.allele.value_counts())

    quantitative = iedb_df.loc[iedb_df["Units"] == "nM"].copy()
    quantitative["measurement_kind"] = "affinity"
    quantitative["measurement_type"] = "quantitative"
    quantitative["measurement_inequality"] = quantitative[
        "Measurement Inequality"
    ].fillna("=").map(lambda s: {">=": ">", "<=": "<"}.get(s, s))
    print("Quantitative measurements: %d" % len(quantitative))

    qualitative = iedb_df.loc[iedb_df["Units"].isnull()].copy()
    qualitative["measurement_type"] = "qualitative"
    qualitative["measurement_kind"] = qualitative[
        "Method"
    ].str.contains("mass spec").map({
        True: "mass_spec",
        False: "affinity",
    })
    print("Qualitative measurements: %d" % len(qualitative))

    qualitative["Quantitative measurement"] = (
        qualitative["Qualitative Measurement"].map(QUALITATIVE_TO_AFFINITY))
    qualitative["measurement_inequality"] = (
        qualitative["Qualitative Measurement"].map(QUALITATIVE_TO_INEQUALITY))

    print("Qualitative measurements (possibly after dropping MS): %d" % (
        len(qualitative)))

    iedb_df = pandas.concat(
        (
            ([quantitative]) +
            ([qualitative] if include_qualitative else [])),
        ignore_index=True)

    print("IEDB measurements per allele:\n%s" % iedb_df.allele.value_counts())

    print("Subselecting to valid peptides. Starting with: %d" % len(iedb_df))
    iedb_df["Description"] = iedb_df.Name.str.strip()
    iedb_df = iedb_df.loc[
        iedb_df.Description.str.match("^[ACDEFGHIKLMNPQRSTVWY]+$")
    ]
    print("Now: %d" % len(iedb_df))

    print("Annotating last author and category")
    iedb_df["last_author"] = iedb_df.Authors.map(
        lambda x: (
            x.split(";")[-1]
            .split(",")[-1]
            .split(" ")[-1]
            .strip()
            .replace("*", ""))).values
    iedb_df["category"] = (
        iedb_df["last_author"] + " - " + iedb_df["Method"]).values

    train_data = pandas.DataFrame()
    train_data["peptide"] = iedb_df.Description.values
    train_data["measurement_value"] = iedb_df[
        "Quantitative measurement"
    ].values
    train_data["measurement_source"] = iedb_df.category.values
    train_data["measurement_inequality"] = iedb_df.measurement_inequality.values

    train_data["allele"] = iedb_df["allele"].values
    train_data["original_allele"] = iedb_df["Allele Name"].values
    train_data["measurement_type"] = iedb_df["measurement_type"].values
    train_data["measurement_kind"] = iedb_df["measurement_kind"].values
    measurement_columns = list(train_data.columns)
    train_data[PROVENANCE_COLUMN] = iedb_df[PROVENANCE_COLUMN].values
    train_data = deduplicate_measurements(
        train_data, measurement_columns).reset_index(drop=True)

    return train_data


def load_data_additional_ms(filename):
    df = pandas.read_csv(filename, dtype={"sample_id": str, "original_pmid": str})
    df = annotate_sources(df, filename, "additional-ms", study_column="original_pmid",
                          sample_column="sample_id", assay_column="assay_id")
    print("Loaded additional MS", filename, df.shape)
    print(df)
    print("Entries:", len(df))

    print("Subselecting to monoallelic")
    df = df.loc[
        df.format == "MONOALLELIC"
    ].copy()
    print("Now", len(df))

    df["allele"] = df["hla"].map(normalize_allele_name_or_return_unknown)
    assert not (df.allele == "UNKNOWN").any(), (
        list(df.loc[df.allele == "UNKNOWN"].hla.unique()))
    df["measurement_value"] = QUALITATIVE_TO_AFFINITY["Positive"]
    df["measurement_inequality"] = "<"
    df["measurement_type"] = "qualitative"
    df["measurement_kind"] = "mass_spec"
    df["measurement_source"] = "MS:pmid:" + df["original_pmid"].map(str)
    df["original_allele"] = ""
    return df


def run():
    args = parser.parse_args(sys.argv[1:])

    dfs = []
    for filename in args.data_iedb:
        df = load_data_iedb(filename)
        dfs.append(df)
    for filename in args.data_kim2014:
        df = load_data_kim2014(filename)
        df["allele_peptide"] = df.allele + "_" + df.peptide

        # Give precedence to IEDB data.
        if dfs:
            iedb_df = dfs[0]
            iedb_df["allele_peptide"] = iedb_df.allele + "_" + iedb_df.peptide
            print("Dropping kim2014 data present in IEDB.")
            df = df.loc[
                ~df.allele_peptide.isin(iedb_df.allele_peptide)
            ]
            print("Kim2014 data now: %s" % str(df.shape))
        dfs.append(df)
    for filename in args.data_systemhc_atlas:
        df = load_data_systemhc_atlas(filename)
        dfs.append(df)

    for filename in args.data_additional_ms:
        df = load_data_additional_ms(filename)
        dfs.append(df)

    df = pandas.concat(dfs, ignore_index=True)
    print("Combined df: %s" % (str(df.shape)))

    print("Removing combined duplicates")
    df = deduplicate_measurements(
        df, ["allele", "peptide", "measurement_value", "measurement_kind"])
    print("New combined df: %s" % (str(df.shape)))

    df = df[[
        "allele",
        "peptide",
        "measurement_value",
        "measurement_inequality",
        "measurement_type",
        "measurement_kind",
        "measurement_source",
        "original_allele",
        PROVENANCE_COLUMN,
    ]].sort_values(["allele", "peptide"]).dropna()

    print("Final combined df: %s" % (str(df.shape)))

    print("Measurement sources:")
    print(df.measurement_source.value_counts())

    print("Measurement kind:")
    print(df.measurement_kind.value_counts())

    print("Measurement source / kind:")
    print(
        df.groupby(
            ["measurement_source", "measurement_kind"]
        ).peptide.count().sort_values())

    def write(write_df, filename):
        filename = os.path.abspath(filename)
        write_df.to_csv(filename, index=False)
        print("Wrote [%d lines]: %s" % (len(write_df), filename))

    write(df, args.out_csv)
    if args.out_affinity_csv:
        write(
            df.loc[df.measurement_kind == "affinity"],
            args.out_affinity_csv)
    if args.out_mass_spec_csv:
        write(
            df.loc[df.measurement_kind == "mass_spec"],
            args.out_mass_spec_csv)


if __name__ == '__main__':
    run()
