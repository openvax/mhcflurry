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
Simple, relatively naive parallel map implementation for HPC clusters.

Used for training MHCflurry models.
"""
import importlib
import sys
import os
import time
import argparse
import pickle
import subprocess
import shutil
import uuid
from shlex import quote
from typing import Any

from .cli_args import add_cluster_parallelism_args  # noqa: F401
from .parallelism import (
    call_wrapped_kwargs,
    configure_cluster_worker_torch_compile_threads,
)
from .class1_affinity_predictor import Class1AffinityPredictor
from .common import install_sigusr1_stack_trace_handler


def _allocate_cluster_work_dir(results_workdir):
    """
    Atomically allocate a unique per-submission cluster work directory.

    The directory name keeps the submission time as a sortable prefix and
    adds a random suffix, so simultaneous submissions that share a results
    root (including submissions started within the same wall-clock second)
    cannot collide. Creation uses ``os.mkdir``, which fails if the name is
    already taken, and retries with a fresh suffix on collision.

    Parameters
    ----------
    results_workdir : str
        Shared results root under which the submission directory is
        created. It is created, including any missing parent directories,
        if it does not exist yet.

    Returns
    -------
    str
        Absolute path of the newly created submission directory.
    """
    results_root = os.path.abspath(results_workdir)
    os.makedirs(results_root, exist_ok=True)
    timestamp = int(time.time())
    while True:
        work_dir = os.path.join(
            results_root, "%d-%s" % (timestamp, uuid.uuid4().hex))
        try:
            os.mkdir(work_dir)
        except FileExistsError:
            continue
        return work_dir


def cluster_results_from_args(
        args,
        work_function,
        work_items,
        constant_data=None,
        input_serialization_method="pickle",
        result_serialization_method="pickle",
        clear_constant_data=False):
    """
    Parallel map configurable using commandline arguments. See the
    cluster_results() function for docs.

    The `args` parameter should be an argparse.Namespace from an argparse parser
    generated using the add_cluster_parallelism_args() function.


    Parameters
    ----------
    args : argparse.Namespace
        Parsed cluster configuration.
    work_function : callable
        Function called with each item's keyword arguments and constant_data.
    work_items : iterable of dict
        Keyword arguments for each work item.
    constant_data : object, optional
        Shared input made available to each job.
    input_serialization_method : str
        Input serializer: 'pickle' or 'dill'.
    result_serialization_method : str
        Result serializer: 'pickle' or 'save_predictor'.
    clear_constant_data : bool
        Clear the shared-input dictionary after serialization to free memory.

    Returns
    -------
    generator
    """
    return cluster_results(
        work_function=work_function,
        work_items=work_items,
        constant_data=constant_data,
        submit_command=args.cluster_submit_command,
        results_workdir=args.cluster_results_workdir,
        additional_complete_file=args.additional_complete_file,
        script_prefix_path=args.cluster_script_prefix_path,
        input_serialization_method=input_serialization_method,
        result_serialization_method=result_serialization_method,
        max_retries=args.cluster_max_retries,
        clear_constant_data=clear_constant_data
    )


def cluster_results(
        work_function,
        work_items,
        constant_data=None,
        submit_command="sh",
        results_workdir="./cluster-workdir",
        additional_complete_file=None,
        script_prefix_path=None,
        input_serialization_method="pickle",
        result_serialization_method="pickle",
        max_retries=3,
        clear_constant_data=False):
    """
    Parallel map on an HPC cluster.

    Returns [work_function(item) for item in work_items] where each invocation
    of work_function is performed as a separate HPC cluster job. Results are
    yielded as completed jobs are observed, not in input order.

    Optionally, "constant data" can be specified, which will be passed to
    each work_function() invocation as a keyword argument called constant_data.
    This data is serialized once and all workers read it from the same source,
    which is more efficient than serializing it separately for each worker.

    Each worker's input is serialized to a shared NFS directory and the
    submit_command is used to launch a job to process that input. The shared
    filesystem is polled occasionally to watch for results, which are fed back
    to the user.

    Parameters
    ----------
    work_function : A -> B
    work_items : list of A
    constant_data : object
    submit_command : string
        For running on LSF, we use "bsub" here.
    results_workdir : string
        Path to NFS shared directory where inputs and results can be written
    script_prefix_path : string
        Path to script that will be invoked to run each worker. A line calling
        the _mhcflurry-cluster-worker-entry-point command will be appended to
        the contents of this file.
    result_serialization_method : string, one of "pickle" or "save_predictor"
        The "save_predictor" works only when the return type of work_function
        is Class1AffinityPredictor
    input_serialization_method : str
        Input/context serialization format (pickle or dill).
    additional_complete_file : str, optional
        Alternative worker-completion marker, relative to the job directory.
        Its presence also triggers result/error inspection.
    max_retries : int
        How many times to attempt to re-launch a failed worker
    clear_constant_data : bool
        If True, the constant data dict is cleared on the launching host after
        it is serialized to disk.

    Returns
    -------
    generator of B
    """

    if input_serialization_method == "dill":
        input_serialization_module = importlib.import_module("dill")
    else:
        assert input_serialization_method == "pickle"
        input_serialization_module = pickle

    constant_payload = {
        'constant_data': constant_data,
        'function': work_function,
    }
    work_dir = _allocate_cluster_work_dir(results_workdir)

    constant_payload_path = os.path.join(
        work_dir,
        "global_data." + input_serialization_method)
    with open(constant_payload_path, "wb") as fd:
        input_serialization_module.dump(
            constant_payload,
            fd,
            protocol=input_serialization_module.HIGHEST_PROTOCOL)
    print("Wrote:", constant_payload_path)
    if clear_constant_data and constant_data is not None:
        constant_data.clear()
        print("Cleared constant data to free up memory.")

    if script_prefix_path:
        with open(script_prefix_path) as fd:
            script_prefix = fd.read()
    else:
        script_prefix = "#!/bin/bash"

    result_items: list[dict[str, Any]] = []

    for (i, item) in enumerate(work_items):
        item_workdir = os.path.join(
            work_dir, "work-item.%03d-of-%03d" % (i, len(work_items)))
        os.mkdir(item_workdir)

        item_data_path = os.path.join(
            item_workdir, "data." + input_serialization_method)
        with open(item_data_path, "wb") as fd:
            input_serialization_module.dump(
                item, fd, protocol=input_serialization_module.HIGHEST_PROTOCOL)
        print("Wrote:", item_data_path)

        item_result_path = os.path.join(item_workdir, "result")
        item_error_path = os.path.join(item_workdir, "error.pkl")
        item_finished_path = os.path.join(item_workdir, "COMPLETE")

        item_script_pieces = [
            script_prefix.format(work_item_num=i, work_dir=item_workdir)
        ]
        worker_command = os.environ.get(
            "MHCFLURRY_CLUSTER_WORKER_COMMAND",
            "_mhcflurry-cluster-worker-entry-point"
        )
        item_script_pieces.append(" ".join([
            worker_command,
            "--constant-data", quote(constant_payload_path),
            "--worker-data", quote(item_data_path),
            "--result-out", quote(item_result_path),
            "--error-out", quote(item_error_path),
            "--complete-dir", quote(item_finished_path),
            "--input-serialization-method", input_serialization_method,
            "--result-serialization-method", result_serialization_method,
        ]))
        item_script = "\n".join(item_script_pieces)
        item_script_path = os.path.join(
            item_workdir,
            "run.%d.sh" % i)
        with open(item_script_path, "w") as fd:
            fd.write(item_script)
        print("Wrote:", item_script_path)

        launch_command = " ".join([
            submit_command, "<", quote(item_script_path)
        ])
        subprocess.check_call(launch_command, shell=True)
        print("Invoked", launch_command)

        result_items.append({
            'work_dir': item_workdir,
            'finished_path': item_finished_path,
            'result_path': item_result_path,
            'error_path': item_error_path,
            'retry_num': 0,
            'launch_command': launch_command,
        })

    def result_generator():
        additional_complete_file_path = None
        start = time.time()
        while result_items:
            print("[%0.1f sec elapsed] waiting on %d / %d items." % (
                time.time() - start, len(result_items), len(work_items)))
            while True:
                result_item = None
                for d in result_items:
                    if additional_complete_file:
                        additional_complete_file_path = os.path.join(
                            d['work_dir'], additional_complete_file)
                    if os.path.exists(d['finished_path']):
                        result_item = d
                        break
                    if (additional_complete_file and
                            additional_complete_file_path is not None and
                            os.path.exists(additional_complete_file_path)):
                        result_item = d
                        print("Exists", additional_complete_file_path)
                        break

                if result_item is None:
                    time.sleep(60)
                else:
                    result_items.remove(result_item)
                    break

            complete_dir = result_item['finished_path']
            result_path = result_item['result_path']
            error_path = result_item['error_path']
            retry_num = result_item['retry_num']
            launch_command = result_item['launch_command']

            print("[%0.1f sec elapsed] processing item %s" % (
                time.time() - start, result_item))

            if os.path.exists(error_path) or not os.path.exists(result_path):
                if os.path.exists(error_path):
                    print("Error path exists", error_path)
                    try:
                        with open(error_path, "rb") as fd:
                            exception = pickle.load(fd)
                            print(exception)
                    except Exception as e:
                        exception = RuntimeError(
                            "Error, but couldn't read error path: %s %s" % (
                                type(e), str(e)))
                else:
                    exception = RuntimeError("Error, but no exception saved")
                if not os.path.exists(result_path):
                    print("Result path does NOT exist", result_path)

                if retry_num < max_retries:
                    print("Relaunching", launch_command)
                    attempt_dir = os.path.join(
                        result_item['work_dir'], "attempt.%d" % retry_num)
                    os.makedirs(attempt_dir, exist_ok=True)
                    if os.path.exists(complete_dir):
                        shutil.move(complete_dir, attempt_dir)  # directory
                    if (additional_complete_file and
                            additional_complete_file_path is not None and
                            os.path.exists(additional_complete_file_path)):
                        shutil.move(additional_complete_file_path, attempt_dir)
                    if os.path.exists(error_path):
                        shutil.move(error_path, attempt_dir)
                    if os.path.exists(result_path):
                        shutil.move(result_path, attempt_dir)
                    subprocess.check_call(launch_command, shell=True)
                    print("Invoked", launch_command)
                    result_item['retry_num'] += 1
                    result_items.append(result_item)
                    continue
                else:
                    print("Max retries exceeded", max_retries)
                    raise exception

            if os.path.exists(result_path):
                print("Result path exists", result_path)
                if result_serialization_method == "save_predictor":
                    result = Class1AffinityPredictor.load(result_path)
                elif result_serialization_method == "pickle":
                    with open(result_path, "rb") as fd:
                        result = pickle.load(fd)
                else:
                    raise ValueError(
                        "Unsupported serialization method",
                        result_serialization_method)

                yield result
            else:
                raise RuntimeError("Results do not exist", result_path)

    return result_generator()


parser = argparse.ArgumentParser(
    usage="Entry point for cluster workers")
parser.add_argument(
    "--constant-data",
    required=True,
)
parser.add_argument(
    "--worker-data",
    required=True,
)
parser.add_argument(
    "--result-out",
    required=True,
)
parser.add_argument(
    "--error-out",
    required=True,
)
parser.add_argument(
    "--complete-dir",
)
parser.add_argument(
    "--input-serialization-method",
    choices=("pickle", "dill"),
    default="pickle")
parser.add_argument(
    "--result-serialization-method",
    choices=("pickle", "save_predictor"),
    default="pickle")


def worker_entry_point(argv=None):
    """
    Entry point for the worker command.

    Parameters
    ----------
    argv : list of string, optional
    """
    if argv is None:
        argv = sys.argv[1:]
    install_sigusr1_stack_trace_handler()

    args = parser.parse_args(argv)

    if args.input_serialization_method == "dill":
        input_serialization_module = importlib.import_module("dill")
    else:
        assert args.input_serialization_method == "pickle"
        input_serialization_module = pickle

    with open(args.constant_data, "rb") as fd:
        constant_payload = input_serialization_module.load(fd)

    with open(args.worker_data, "rb") as fd:
        worker_data = input_serialization_module.load(fd)

    kwargs = dict(worker_data)
    if constant_payload['constant_data'] is not None:
        kwargs['constant_data'] = constant_payload['constant_data']

    try:
        configure_cluster_worker_torch_compile_threads()
        result = call_wrapped_kwargs(constant_payload['function'], kwargs)
        if args.result_serialization_method == 'save_predictor':
            result.save(args.result_out)
        else:
            with open(args.result_out, "wb") as fd:
                pickle.dump(result, fd, pickle.HIGHEST_PROTOCOL)
        print("Wrote:", args.result_out)
    except Exception as e:
        print("Exception: ", e)
        with open(args.error_out, "wb") as fd:
            pickle.dump(e, fd, pickle.HIGHEST_PROTOCOL)
        print("Wrote:", args.error_out)
        raise
    finally:
        if args.complete_dir:
            os.mkdir(args.complete_dir)
            print("Created: ", args.complete_dir)
