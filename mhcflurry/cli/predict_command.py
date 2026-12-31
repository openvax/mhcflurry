# PYTHON_ARGCOMPLETE_OK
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
Predict binding affinity, antigen processing and presentation for peptides.

Provide a CSV or use --alleles and --peptides. Use --affinity-only for binding
affinity alone. Results go to stdout unless --out is given.

Examples:
  mhcflurry predict INPUT.csv --out RESULT.csv
  mhcflurry predict --alleles HLA-A0201 --peptides SIINFEKL DENDREKLLL
  mhcflurry predict --alleles 'HLA-A*02:01;HLA-A*03:01' --peptides SIINFEKL

CSV columns: allele, peptide, n_flank and c_flank. Available N/C flanks are
used by default; use --no-flanking to compare without sequence context. Flank
columns may be omitted when context is unavailable, and a flank cell may be
empty for a peptide at a protein terminus. Input columns are preserved in the
output. Separate --alleles arguments are independent queries, each scored
against every peptide. Delimit alleles within a CSV cell or quoted argument
with commas, semicolons or spaces to score one MHC allele set; its row reports
the strongest binding allele.

Output columns (prefixed by --prediction-column-prefix):
  affinity                  Binding affinity (IC50 nM; lower is tighter)
  affinity_percentile       Affinity percentile rank (0-100%; lower is tighter)
  processing_score          Antigen processing score (0-1; higher is stronger)
  presentation_score        Presentation score (0-1; higher is stronger)
  presentation_percentile   Presentation percentile (0-100%; lower is tighter)
"""
import sys
import itertools
import logging
import os
import re

import argcomplete

from .completion import is_completing
from .help import HelpArgumentParser
from ..cli_args import add_alleles_arg, add_out_arg, positive_int_arg
from ..downloads import get_default_class1_presentation_models_dir, get_model_release_dir
from ..parallelism import add_prediction_parallelism_args
from ..version import __version__


parser = HelpArgumentParser(
    usage="%(prog)s [OPTIONS] [INPUT.csv]",
    description=__doc__,
    add_help=False)


input_args = parser.add_argument_group(title="Input (required)")
input_args.add_argument(
    "input",
    metavar="INPUT.csv",
    nargs="?",
    help="Input CSV")
add_alleles_arg(
    input_args,
    metavar="ALLELE",
    help="MHC allele or allele-set queries (exclusive with an input CSV). "
    "Separate arguments are independent queries; delimit alleles within one "
    "argument with ';' or ',' to score them as one MHC allele set.")
input_args.add_argument(
    "--peptides",
    metavar="PEPTIDE",
    nargs="+",
    help="Peptides to predict (exclusive with passing an input CSV)")

input_mod_args = parser.add_argument_group(title="Input options")
input_mod_args.add_argument(
    "--allele-column",
    metavar="NAME",
    default="allele",
    help="Input column name for MHC allele or delimited allele-set queries. "
    "Default: '%(default)s'")
input_mod_args.add_argument(
    "--peptide-column",
    metavar="NAME",
    default="peptide",
    help="Input column name for peptides. Default: '%(default)s'")
input_mod_args.add_argument(
    "--n-flank-column",
    metavar="NAME",
    default="n_flank",
    help="Column giving N-terminal flanking sequence. Default: '%(default)s'")
input_mod_args.add_argument(
    "--c-flank-column",
    metavar="NAME",
    default="c_flank",
    help="Column giving C-terminal flanking sequence. Default: '%(default)s'")
input_mod_args.add_argument(
    "--no-throw",
    action="store_true",
    default=False,
    help="Return NaNs for unsupported alleles or peptides instead of raising")
input_mod_args.add_argument(
    "--expand-serotypes",
    action="store_true",
    default=False,
    help="Expand class-I MHC serotype queries (e.g. HLA-A2, HLA-B7) into "
    "their supported member alleles and pool predictions across members.")
input_mod_args.add_argument(
    "--max-serotype-members",
    type=positive_int_arg,
    metavar="N",
    default=None,
    help="Cap the number of expanded member alleles per serotype "
    "(requires --expand-serotypes).")
input_mod_args.add_argument(
    "--serotype-pooling",
    choices=("min", "mean", "max"),
    default="min",
    help="How to pool raw IC50 (nM) affinities across expanded serotype "
    "members. Default: '%(default)s'. 'mean' and 'max' require "
    "--expand-serotypes and --affinity-only.")

output_args = parser.add_argument_group(title="Output options")
add_out_arg(output_args, metavar="OUTPUT.csv", help="Output CSV")
output_args.add_argument(
    "--prediction-column-prefix",
    metavar="NAME",
    default="mhcflurry_",
    help="Prefix for output column names. Default: ``%(default)s``")
output_args.add_argument(
    "--output-delimiter",
    metavar="CHAR",
    default=",",
    help="Delimiter character for results. Default: '%(default)s'")
output_args.add_argument(
    "--float-format",
    metavar="FMT",
    default=None,
    help="Optional printf-style float format for numeric CSV columns "
    "(e.g. '%%.4f' or '%%.6g'). Default: full float precision.")
output_args.add_argument(
    "--no-affinity-percentile",
    default=False,
    action="store_true",
    help="Do not include affinity percentile rank")
output_args.add_argument(
    "--always-include-best-allele",
    default=False,
    action="store_true",
    help="Always include the best_allele column even when it is identical "
    "to the allele column (i.e. all queries are monoallelic).")

model_args = parser.add_argument_group(title="Model options")
model_selection = model_args.add_mutually_exclusive_group()
model_selection.add_argument(
    "--models",
    metavar="DIR",
    default=None,
    help="Directory containing models. Either a binding affinity predictor or "
    "a presentation predictor can be used. "
    "Default: %s" % (
        # Resolving the path reads the download catalogue; a Tab press
        # does not need it.
        "the models_class1_presentation download" if is_completing()
        else get_default_class1_presentation_models_dir(test_exists=False)))
model_selection.add_argument(
    "--model-release",
    metavar="RELEASE",
    help="Use the presentation weights from a download release, overriding model "
    "path defaults. List choices: mhcflurry downloads releases models_class1_presentation.")

model_args.add_argument(
    "--affinity-only",
    action="store_true",
    default=False,
    help="Affinity prediction only (no antigen processing or presentation)")
model_args.add_argument(
    "--no-flanking",
    action="store_true",
    default=False,
    help="Do not use flanking sequence information even when available")

add_prediction_parallelism_args(parser)

helper_args = parser.add_argument_group(title="Help")
helper_args.add_argument(
    "-h", "--help",
    action="help",
    help="Show this help message and exit"
)
helper_args.add_argument(
    "--list-supported-alleles",
    action="store_true",
    default=False,
    help="Prints the list of supported alleles and exits"
)
helper_args.add_argument(
    "--list-supported-peptide-lengths",
    action="store_true",
    default=False,
    help="Prints the list of supported peptide lengths and exits"
)
helper_args.add_argument(
    "--version",
    action="version",
    version="mhcflurry %s" % __version__,
)


_PREDICTOR_CACHE = {}
_ALLELE_LIST_DELIMITER_RE = re.compile(r"[;,\s]+")


def _split_allele_string(allele_string):
    return [
        allele for allele in _ALLELE_LIST_DELIMITER_RE.split(str(allele_string))
        if allele
    ]


def _detect_affinity_only_models(models_dir):
    """
    Detect whether ``models_dir`` is an affinity-only bundle without
    importing torch or loading the predictor.

    We need this in the CLI before deciding whether to fork worker
    processes: on Linux the parent must stay CUDA-clean so per-worker
    ``CUDA_VISIBLE_DEVICES`` pinning takes effect. A presentation bundle
    is identified by the presence of ``weights.csv`` at the top level.
    """
    return not os.path.exists(os.path.join(models_dir, "weights.csv"))


def _supported_alleles_for_command(models_dir):
    from ..affinity.persistence import read_supported_alleles

    return read_supported_alleles(models_dir)


def _supported_peptide_lengths_for_command(models_dir):
    from ..affinity.persistence import read_supported_peptide_lengths

    return read_supported_peptide_lengths(models_dir)


def _load_predictor_for_command(models_dir):
    """
    Load a presentation predictor or wrap an affinity-only predictor.

    Returns
    -------
    tuple
        ``(predictor, affinity_only_models)``.
    """
    from ..class1_presentation_predictor import Class1PresentationPredictor
    from ..class1_affinity_predictor import Class1AffinityPredictor

    cache_key = os.path.abspath(models_dir)
    if cache_key not in _PREDICTOR_CACHE:
        if os.path.exists(os.path.join(models_dir, "weights.csv")):
            predictor = Class1PresentationPredictor.load(models_dir)
            affinity_only_models = False
        else:
            affinity_predictor = Class1AffinityPredictor.load(models_dir)
            predictor = Class1PresentationPredictor(
                affinity_predictor=affinity_predictor)
            affinity_only_models = True
        _PREDICTOR_CACHE[cache_key] = (predictor, affinity_only_models)
    return _PREDICTOR_CACHE[cache_key]


def _allele_string_to_alleles(df, allele_column):
    return (
        df.drop_duplicates(allele_column).set_index(
            allele_column, drop=False)[
                allele_column
        ].map(_split_allele_string)).to_dict()


def _predict_dataframe_chunk(predictor, df, options):
    allele_string_to_alleles = _allele_string_to_alleles(
        df, options["allele_column"])

    serotype_kwargs = {}
    if options.get("expand_serotypes", False):
        serotype_kwargs["expand_serotypes"] = True
        if options.get("max_serotype_members") is not None:
            serotype_kwargs["max_serotype_members"] = options[
                "max_serotype_members"]

    if options["affinity_only"]:
        affinity_kwargs = dict(serotype_kwargs)
        if options.get("affinity_pooling", "min") != "min":
            affinity_kwargs["affinity_pooling"] = options["affinity_pooling"]
        predictions = predictor.predict_affinity(
            peptides=df[options["peptide_column"]].values,
            alleles=allele_string_to_alleles,
            sample_names=df[options["allele_column"]],
            throw=options["throw"],
            include_affinity_percentile=options[
                "include_affinity_percentile"],
            model_kwargs=options["affinity_model_kwargs"],
            **affinity_kwargs)
    else:
        n_flanks = None
        c_flanks = None
        if options["use_flanking"]:
            n_flanks = df[options["n_flank_column"]].values
            c_flanks = df[options["c_flank_column"]].values

        predictions = predictor.predict(
            peptides=df[options["peptide_column"]].values,
            n_flanks=n_flanks,
            c_flanks=c_flanks,
            alleles=allele_string_to_alleles,
            sample_names=df[options["allele_column"]],
            throw=options["throw"],
            include_affinity_percentile=options[
                "include_affinity_percentile"],
            affinity_model_kwargs=options["affinity_model_kwargs"],
            processing_batch_size=options["processing_batch_size"],
            **serotype_kwargs)

    predictions = predictions.reset_index(drop=True)
    predictions.index = df.index
    if "peptide_num" in predictions.columns:
        predictions["peptide_num"] = predictions.index
    return predictions


def _predict_dataframe_chunk_worker(work_item):
    predictor, _ = _load_predictor_for_command(work_item["models_dir"])
    predictions = _predict_dataframe_chunk(
        predictor, work_item["dataframe"], work_item["options"])
    return work_item["chunk_num"], predictions

def run(argv=sys.argv[1:]):
    argcomplete.autocomplete(parser)
    if not argv:
        parser.print_help()
        parser.exit(1)

    args = parser.parse_args(argv)

    try:
        selected_models_dir = (
            get_model_release_dir(args.model_release) if args.model_release else None)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))

    models_dir = args.models or selected_models_dir
    if models_dir is None:
        # The reason we set the default here instead of in the argument parser
        # is that we want to test_exists at this point, so the user gets a
        # message instructing them to download the models if needed.
        try:
            models_dir = get_default_class1_presentation_models_dir(test_exists=True)
        except RuntimeError as error:
            parser.error(str(error))
    elif not os.path.isdir(models_dir):
        parser.error("--models: no such directory: %s" % models_dir)

    if args.list_supported_alleles:
        try:
            print("\n".join(_supported_alleles_for_command(models_dir)))
        except (FileNotFoundError, OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))
        return

    if args.list_supported_peptide_lengths:
        try:
            min_len, max_len = _supported_peptide_lengths_for_command(models_dir)
        except (FileNotFoundError, OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))
        print("\n".join([str(length) for length in range(min_len, max_len + 1)]))
        return

    import pandas
    from ..encodable_sequences import EncodingError
    from ..parallelism import (
        chunk_ranges_for_local_parallelism,
        num_workers_per_gpu_from_args,
        worker_pool_with_gpu_assignments_from_args,
    )
    from ..pytorch_sizing import default_prediction_batch_is_auto
    from ..workload_planning import (
        WORKLOAD_AFFINITY_INFERENCE,
        WORKLOAD_PRESENTATION_INFERENCE,
        model_artifact_size_bytes,
        path_size_bytes,
    )

    # It's hard to pass a tab in a shell, so we correct a common error:
    if args.output_delimiter == "\\t":
        args.output_delimiter = "\t"
    if len(args.output_delimiter) != 1:
        parser.error(
            "--output-delimiter must be a single character, got %r"
            % (args.output_delimiter,)
        )
    if args.out:
        out_dir = os.path.dirname(args.out)
        if out_dir and not os.path.isdir(out_dir):
            parser.error(
                "--out: parent directory does not exist: %s" % out_dir
            )

    # Detect models type by file presence so the parent stays torch-free
    # on paths that will fork workers. Workers pin to GPUs via
    # CUDA_VISIBLE_DEVICES, which only works when the parent has not
    # initialized CUDA.
    affinity_only_models = _detect_affinity_only_models(models_dir)
    if affinity_only_models and not args.affinity_only:
        logging.warning(
            "Specified models are an affinity predictor, which implies "
            "--affinity-only. Specify this argument to silence this warning.")
        args.affinity_only = True

    if args.max_serotype_members is not None and not args.expand_serotypes:
        parser.error("--max-serotype-members requires --expand-serotypes")
    if args.serotype_pooling != "min":
        if not args.expand_serotypes:
            parser.error(
                "--serotype-pooling %s requires --expand-serotypes"
                % args.serotype_pooling
            )
        if not args.affinity_only:
            parser.error(
                "--serotype-pooling %s requires --affinity-only"
                % args.serotype_pooling
            )

    if args.input:
        if args.alleles or args.peptides:
            parser.error(
                "If an input file is specified, do not specify --alleles "
                "or --peptides")
        # Keep empty cells as "" rather than NaN: an empty flank means the
        # peptide is at a protein terminus, and "NA" is a valid residue string.
        try:
            df = pandas.read_csv(args.input, keep_default_na=False)
        except (FileNotFoundError, OSError, ValueError) as error:
            parser.error(str(error))
        print(
            "Read input CSV with %d rows, columns are: %s" % (
                len(df), ", ".join(df.columns)),
            file=sys.stderr)
        for col in [args.allele_column, args.peptide_column]:
            if col not in df.columns:
                parser.error(
                    "No such column '%s' in CSV. Columns are: %s" % (
                        col, ", ".join(["'%s'" % c for c in df.columns])))
    else:
        if not args.alleles or not args.peptides:
            parser.error(
                "Specify either an input CSV file or both the "
                "--alleles and --peptides arguments")

        pairs = list(itertools.product(args.alleles, args.peptides))
        df = pandas.DataFrame({
            args.allele_column: [p[0] for p in pairs],
            args.peptide_column: [p[1] for p in pairs],
        })
        logging.info(
            "Predicting for %d alleles and %d peptides = %d predictions" % (
                len(args.alleles), len(args.peptides), len(df)))

    df = df.reset_index(drop=True)
    allele_string_to_alleles = _allele_string_to_alleles(
        df, args.allele_column)

    use_flanking = (
        not args.no_flanking
        and args.n_flank_column in df.columns
        and args.c_flank_column in df.columns
    )
    if not args.affinity_only and not args.no_flanking and not use_flanking:
        logging.warning(
            "No flanking information provided. Specify --no-flanking "
            "to silence this warning")

    workload_name = (
        WORKLOAD_AFFINITY_INFERENCE
        if args.affinity_only
        else WORKLOAD_PRESENTATION_INFERENCE
    )
    workload_hints = {
        "data_bytes": path_size_bytes(args.input),
        "elastic_batch": default_prediction_batch_is_auto(),
        "model_bytes": model_artifact_size_bytes(models_dir),
        "prediction_rows": len(df),
    }

    if len(df) == 0:
        # No rows means no worker pool. Build a zero-row DataFrame that
        # carries the same prediction-column schema the populated path
        # would have produced, so downstream readers and threshold
        # filters don't choke on a schema-less object. Mirrors the
        # predict-scan empty-input fast path.
        predictor, _ = _load_predictor_for_command(models_dir)
        predictions = pandas.DataFrame(
            columns=predictor.predict_columns(
                affinity_only=args.affinity_only,
                use_flanking=use_flanking,
                include_affinity_percentile=(
                    not args.no_affinity_percentile),
            ))
        predictions.index = df.index
    else:
        worker_pool = worker_pool_with_gpu_assignments_from_args(
            args,
            workload_name=workload_name,
            workload_hints=workload_hints,
            # Workers run PyTorch inference and pin to GPUs via
            # CUDA_VISIBLE_DEVICES. Force spawn so they don't inherit
            # any PyTorch / CUDA state from the parent (matches predict-scan).
            start_method="spawn",
        )
        affinity_model_kwargs = {}
        if hasattr(args, "max_workers_per_gpu"):
            affinity_model_kwargs["num_workers_per_gpu"] = (
                num_workers_per_gpu_from_args(args)
            )

        prediction_options = {
            "affinity_only": args.affinity_only,
            "allele_column": args.allele_column,
            "peptide_column": args.peptide_column,
            "n_flank_column": args.n_flank_column,
            "c_flank_column": args.c_flank_column,
            "use_flanking": use_flanking,
            "throw": not args.no_throw,
            "include_affinity_percentile": not args.no_affinity_percentile,
            "affinity_model_kwargs": affinity_model_kwargs,
            "processing_batch_size": "auto",
            "expand_serotypes": args.expand_serotypes,
            "max_serotype_members": args.max_serotype_members,
            "affinity_pooling": args.serotype_pooling,
        }
        if worker_pool is None:
            # Serial path: no fork will happen, so loading the predictor
            # in this process is safe.
            try:
                predictor, _ = _load_predictor_for_command(models_dir)
                predictions = _predict_dataframe_chunk(
                    predictor, df, prediction_options)
            except (FileNotFoundError, OSError, ValueError, RuntimeError, EncodingError) as error:
                parser.error(str(error))
        else:
            # Parallel path: do NOT load the predictor in this process.
            # Each worker loads it after CUDA_VISIBLE_DEVICES is set,
            # so per-worker GPU pinning takes effect.
            try:
                # Build the work items inside the try so a failure here (e.g.
                # an OOM while copying chunk dataframes) still tears the pool
                # down via the finally rather than leaking non-daemon workers.
                ranges = chunk_ranges_for_local_parallelism(
                    len(df), args.num_jobs)
                work_items = [
                    {
                        "chunk_num": chunk_num,
                        "models_dir": models_dir,
                        "dataframe": df.iloc[start:end].copy(),
                        "options": prediction_options,
                    }
                    for (chunk_num, start, end) in ranges
                ]
                results = worker_pool.imap_unordered(
                    _predict_dataframe_chunk_worker, work_items, chunksize=1)
                chunks = [result for result in results]
                worker_pool.close()
                worker_pool.join()
                worker_pool = None
            except (FileNotFoundError, OSError, ValueError, RuntimeError, EncodingError) as error:
                parser.error(str(error))
            finally:
                # On failure mid-iteration, terminate() rather than
                # close()/join() (which can hang on a wedged worker) and
                # leave non-daemon workers behind.
                if worker_pool is not None:
                    worker_pool.terminate()
                    worker_pool.join()
            # ``df.reset_index(drop=True)`` above guarantees the chunks'
            # row indices form a monotonic 0..N-1 partition, so a
            # chunk_num-ordered concat already preserves input order.
            predictions = pandas.concat(
                [chunk for (_, chunk) in sorted(chunks)],
                axis=0,
            )

    # If each query is just for a single allele, the "best_allele" column
    # is redundant so we remove it. When serotype expansion turns a query into
    # multiple alleles under min-pooling, keep best_allele.
    if not args.always_include_best_allele:
        if args.serotype_pooling != "min":
            if "best_allele" in predictions:
                del predictions["best_allele"]
        else:
            if args.expand_serotypes:
                from ..common import expand_allele_list

                all_monoallelic = all(
                    len(expand_allele_list(
                        a,
                        max_members=args.max_serotype_members,
                        raise_on_error=False,
                    )) <= 1
                    for a in allele_string_to_alleles.values()
                )
            else:
                all_monoallelic = all(
                    len(a) == 1 for a in allele_string_to_alleles.values()
                )
            if all_monoallelic and "best_allele" in predictions:
                del predictions["best_allele"]

    excluded_cols = {"allele", "peptide", "sample_name", "peptide_num"}
    if use_flanking:
        # Input CSV already carries the flank columns verbatim; do not
        # duplicate them under the prediction prefix (#424).
        excluded_cols.update(("n_flank", "c_flank"))
    for col in predictions.columns:
        if col not in excluded_cols:
            df[args.prediction_column_prefix + col] = predictions[col]

    if args.out:
        try:
            df.to_csv(
                args.out,
                index=False,
                sep=args.output_delimiter,
                float_format=args.float_format,
            )
        except OSError as error:
            parser.error(str(error))
        print("Wrote: %s" % args.out, file=sys.stderr)
    else:
        df.to_csv(
            sys.stdout,
            index=False,
            sep=args.output_delimiter,
            float_format=args.float_format,
        )
