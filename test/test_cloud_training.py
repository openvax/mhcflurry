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

"""Tests for cloud/HPC retraining backends and runplz integration (#316)."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest

from mhcflurry import cloud_training
from mhcflurry.cli import main as cli_main
from mhcflurry.version import __version__


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_SCRIPT = REPO_ROOT / "scripts" / "release" / "retrain_evaluate_deploy.sh"
LAUNCHER_SCRIPT = REPO_ROOT / "scripts" / "training" / "launch_pan_allele_training_remote.py"


def _make_fake_runplz(monkeypatch, *, version="5.35.1", detected=None):
    fake_runplz = types.ModuleType("runplz")
    fake_config = types.ModuleType("runplz.config")
    fake_experiments = types.ModuleType("runplz.experiments")

    class FakeImage:
        def __init__(self, base):
            self.base = base
            self.apt_packages = []
            self.pip_packages = []
            self.local_dirs = []

        @classmethod
        def from_registry(cls, base):
            return cls(base)

        def apt_install(self, *packages):
            self.apt_packages.extend(packages)
            return self

        def pip_install(self, *packages):
            self.pip_packages.extend(packages)
            return self

        def pip_install_local_dir(self, path, *, editable=False):
            self.local_dirs.append((path, editable))
            return self

    class FakeApp:
        def __init__(self, name, **kwargs):
            self.name = name
            self.configs = kwargs
            self.repo_root = None
            for key, value in kwargs.items():
                setattr(self, key, value)

        def function(self, **kwargs):
            self.function_options = kwargs
            return lambda fn: fn

        def local_entrypoint(self, *_args, **_kwargs):
            return lambda fn: fn

    fake_runplz.PlacementPolicy = types.SimpleNamespace
    fake_runplz.__version__ = version
    fake_runplz.App = FakeApp
    fake_runplz.Image = FakeImage
    fake_runplz.BrevConfig = lambda **kw: ("BrevConfig", kw)
    fake_runplz.GcpConfig = lambda **kw: ("GcpConfig", kw)
    fake_runplz.AwsConfig = lambda **kw: ("AwsConfig", kw)
    fake_runplz.SlurmConfig = lambda **kw: ("SlurmConfig", kw)
    fake_runplz.ModalConfig = lambda **kw: ("ModalConfig", kw)
    fake_config.BrevConfig = fake_runplz.BrevConfig
    fake_config.GcpConfig = fake_runplz.GcpConfig
    fake_config.AwsConfig = fake_runplz.AwsConfig
    fake_config.SlurmConfig = fake_runplz.SlurmConfig
    fake_config.ModalConfig = fake_runplz.ModalConfig
    fake_experiments.ExperimentArchive = lambda **kw: ("ExperimentArchive", kw)

    default_detected = {
        "brev": types.SimpleNamespace(available=True, reason="brev configured", source="cli"),
        "gcp": types.SimpleNamespace(available=True, reason="gcloud active", source="gcloud"),
        "aws": types.SimpleNamespace(available=False, reason="missing AWS creds", source="env"),
        "modal": types.SimpleNamespace(available=True, reason="modal token", source="toml"),
        "slurm": types.SimpleNamespace(available=False, reason="sbatch not on PATH", source="path"),
    }
    probes = default_detected if detected is None else detected
    seen_verify = []

    def fake_detect(*, verify_network=False):
        seen_verify.append(verify_network)
        return probes

    fake_runplz.detect_backends = fake_detect
    monkeypatch.setitem(sys.modules, "runplz", fake_runplz)
    monkeypatch.setitem(sys.modules, "runplz.config", fake_config)
    monkeypatch.setitem(sys.modules, "runplz.experiments", fake_experiments)
    return fake_runplz, seen_verify


def test_parse_gpu_spec_and_resource_spec():
    assert cloud_training.parse_gpu_spec("A100") == "A100"
    assert cloud_training.parse_gpu_spec("A100, H100 , L4") == ("A100", "H100", "L4")
    assert cloud_training.parse_gpu_spec("none") is None
    assert cloud_training.parse_gpu_spec("") is None

    spec = cloud_training.CloudResourceSpec.from_env({
        "RUNPLZ_GPU": "A100,H100",
        "RUNPLZ_NUM_GPUS": "2",
        "RUNPLZ_MIN_GPU_MEMORY": "40",
        "RUNPLZ_MIN_CPU": "16",
        "RUNPLZ_MIN_MEMORY": "128",
        "RUNPLZ_MIN_DISK": "500",
        "RUNPLZ_LOCAL_NVME_GB": "375",
        "RUNPLZ_TIMEOUT_SECONDS": "14400",
    })
    kwargs = spec.to_function_kwargs(image="img", outputs="gs://bucket/out")
    assert kwargs["gpu"] == ["A100", "H100"]
    assert kwargs["min_gpus"] == 2
    assert kwargs["min_gpu_memory"] == 40
    assert kwargs["min_cpu"] == 16
    assert kwargs["min_memory"] == 128
    assert kwargs["min_disk"] == 500
    assert kwargs["local_nvme_gb"] == 375
    assert kwargs["outputs"] == "gs://bucket/out"
    assert kwargs["timeout"] == 14400

    # Modal clears min_disk automatically.
    modal_kwargs = spec.to_function_kwargs(image="img", backend="modal")
    assert modal_kwargs["min_disk"] is None

    cpu_spec = cloud_training.CloudResourceSpec.from_env({"RUNPLZ_GPU": "none"})
    cpu_kwargs = cpu_spec.to_function_kwargs(image="img")
    assert "gpu" not in cpu_kwargs
    assert "min_gpus" not in cpu_kwargs


def test_validate_runplz_version_range_and_exact():
    cloud_training.validate_runplz_version("5.35.1")
    cloud_training.validate_runplz_version("5.36.0")
    with pytest.raises(ValueError, match="outside supported range"):
        cloud_training.validate_runplz_version("5.35.0")
    with pytest.raises(ValueError, match="outside supported range"):
        cloud_training.validate_runplz_version("5.0.0")
    with pytest.raises(ValueError, match="outside supported range"):
        cloud_training.validate_runplz_version("6.0.0")
    cloud_training.validate_runplz_version("5.0.0", exact_version="5.0.0")
    with pytest.raises(ValueError, match="version mismatch"):
        cloud_training.validate_runplz_version("5.35.1", exact_version="5.0.0")


def test_backend_config_builders_and_build_cloud_app(monkeypatch):
    _make_fake_runplz(monkeypatch)
    assert cloud_training.gcp_config_from_env({}) is None
    assert cloud_training.aws_config_from_env({}) is None
    assert cloud_training.experiment_archive_from_env({}) is None

    with pytest.raises(ValueError, match="RUNPLZ_GCP_PROJECT and RUNPLZ_GCP_ZONE"):
        cloud_training.gcp_config_from_env({"RUNPLZ_GCP_PROJECT": "proj-only"})
    with pytest.raises(ValueError, match="RUNPLZ_AWS_REGION and RUNPLZ_AWS_KEY_NAME"):
        cloud_training.aws_config_from_env({"RUNPLZ_AWS_REGION": "us-east-1"})
    with pytest.raises(ValueError, match="RUNPLZ_EXPERIMENT_ARCHIVE_DIR"):
        cloud_training.experiment_archive_from_env({
            "RUNPLZ_EXPERIMENT_ARCHIVE_BUCKET": "gs://my-archive",
        })

    env = {
        "RUNPLZ_GCP_PROJECT": "my-proj",
        "RUNPLZ_GCP_ZONE": "us-central1-a",
        "RUNPLZ_GCP_FALLBACK_ZONES": "us-central1-b,us-central1-c",
        "RUNPLZ_GCP_SPOT": "1",
        "RUNPLZ_GCP_SPOT_FALLBACK_TO_ON_DEMAND": "1",
        "RUNPLZ_GCP_CAPACITY_WAIT_SECONDS": "120",
        "RUNPLZ_GCP_NO_ADDRESS": "1",
        "RUNPLZ_GCP_ON_FINISH": "delete",
        "RUNPLZ_AWS_REGION": "us-east-1",
        "RUNPLZ_AWS_KEY_NAME": "my-key",
        "RUNPLZ_AWS_SPOT": "1",
        "RUNPLZ_SLURM_HOST": "login.cluster.edu",
        "RUNPLZ_SLURM_GPU_PARTITION": "a100-gpu",
        "RUNPLZ_SLURM_ACCOUNT": "lab",
        "RUNPLZ_SLURM_RUNTIME": "apptainer",
        "RUNPLZ_SLURM_BIND_PATHS": "/data,/scratch",
        "RUNPLZ_MODAL_DETACH": "1",
        "RUNPLZ_EXPERIMENT_ARCHIVE_BUCKET": "gs://mhcflurry-exp",
        "RUNPLZ_EXPERIMENT_ARCHIVE_DIR": "out/release",
        "RUNPLZ_EXPERIMENT_ARCHIVE_REGION": "US-EAST1",
    }
    app = cloud_training.build_cloud_app("test-app", environ=env, repo_root=REPO_ROOT)
    assert app.repo_root == REPO_ROOT
    assert app.gcp_config[0] == "GcpConfig"
    assert app.gcp_config[1]["project"] == "my-proj"
    assert app.gcp_config[1]["fallback_zones"] == ("us-central1-b", "us-central1-c")
    assert app.gcp_config[1]["spot"] is True
    assert app.gcp_config[1]["spot_fallback_to_on_demand"] is True
    assert app.gcp_config[1]["capacity_wait_seconds"] == 120
    assert app.gcp_config[1]["no_address"] is True
    assert app.aws_config[0] == "AwsConfig"
    assert app.aws_config[1]["region"] == "us-east-1"
    assert app.aws_config[1]["key_name"] == "my-key"
    assert app.aws_config[1]["spot"] is True
    assert app.slurm_config[0] == "SlurmConfig"
    assert app.slurm_config[1]["host"] == "login.cluster.edu"
    assert app.slurm_config[1]["gpu_partition"] == "a100-gpu"
    assert app.slurm_config[1]["bind_paths"] == ("/data", "/scratch")
    assert app.modal_config[0] == "ModalConfig"
    assert app.modal_config[1]["detach"] is True
    assert app.experiment_archive[0] == "ExperimentArchive"
    assert app.experiment_archive[1]["bucket"] == "gs://mhcflurry-exp"


def test_cloud_backends_cli_reports_readiness(monkeypatch, capsys):
    _, seen_verify = _make_fake_runplz(monkeypatch, version="5.35.1")
    assert cli_main.main(["train", "cloud-backends", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["runplz_installed"] is True
    assert payload["runplz_compatible"] is True
    by_name = {item["name"]: item for item in payload["backends"]}
    assert set(by_name) == {
        "local", "ssh", "brev-existing", "brev-provision",
        "gcp", "aws", "modal", "slurm",
    }
    assert by_name["gcp"]["ready"] is True
    assert by_name["gcp"]["requires_provision_opt_in"] is True
    assert by_name["aws"]["ready"] is False
    assert by_name["slurm"]["lifecycle"] == "scheduler"
    assert seen_verify == [False]

    assert cli_main.main(["train", "cloud-backends", "--verify-network"]) == 0
    text = capsys.readouterr().out
    assert "Existing machines" in text
    assert "Provisioned cloud backends" in text
    assert "HPC batch scheduler" in text
    assert "gcp" in text and "slurm" in text
    assert seen_verify == [False, True]


def test_cloud_backends_cli_handles_missing_runplz(monkeypatch, capsys):
    monkeypatch.delitem(sys.modules, "runplz", raising=False)
    real_import = cloud_training.importlib.import_module

    def reject_runplz(name, package=None):
        if name == "runplz" or name.startswith("runplz."):
            raise ImportError("no runplz")
        return real_import(name, package)

    monkeypatch.setattr(cloud_training.importlib, "import_module", reject_runplz)
    assert cli_main.main(["train", "cloud-backends", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["runplz_installed"] is False
    assert payload["runplz_compatible"] is False
    by_name = {item["name"]: item for item in payload["backends"]}
    assert by_name["local"]["ready"] is True
    assert by_name["ssh"]["ready"] is True
    assert by_name["gcp"]["ready"] is False
    assert "mhcflurry[cloud]" in by_name["gcp"]["status"]


def test_validate_runplz_provenance_min_version_rejects_old(tmp_path):
    venv = tmp_path / ".venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    py = venv / "bin" / "python"
    site = venv / "lib" / ("python%d.%d" % sys.version_info[:2]) / "site-packages"
    (site / "runplz").mkdir(parents=True)
    (site / "runplz-5.0.0.dist-info").mkdir()
    (site / "runplz" / "__init__.py").write_text('__version__ = "5.0.0"\n')
    (site / "runplz-5.0.0.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: runplz\nVersion: 5.0.0\n"
    )
    result = subprocess.run(
        [
            str(py),
            str(REPO_ROOT / "scripts/release/validate_runplz_provenance.py"),
            "--executable", str(venv / "bin" / "runplz"),
            "--min-version", "5.35.1",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "outside supported range" in result.stdout + result.stderr


def test_retrain_help_documents_all_backends_and_lifecycles():
    result = subprocess.run(
        ["bash", str(WORKFLOW_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    help_text = result.stdout
    for expected in (
        "Existing machines",
        "Provisioned cloud backends",
        "HPC batch scheduler",
        "local",
        "ssh",
        "brev-existing",
        "brev-provision",
        "gcp",
        "aws",
        "modal",
        "slurm",
        "--confirm-provision",
        "--gpu",
        "--min-gpus",
        "--on-finish",
        "--detach",
        "--archive-bucket",
    ):
        assert expected in help_text


@pytest.mark.parametrize(
    ("backend", "extra_args"),
    [
        ("brev-provision", ["--brev-instance", "box-1"]),
        ("gcp", ["--gcp-project", "my-proj", "--gcp-zone", "us-central1-a"]),
        ("aws", ["--aws-region", "us-east-1", "--aws-key-name", "my-key"]),
        ("modal", ["--modal-volume", "my-vol"]),
    ],
)
def test_provisioned_backends_require_confirm_provision_on_live_runs(
    tmp_path, backend, extra_args
):
    result = subprocess.run(
        [
            "bash", str(WORKFLOW_SCRIPT),
            "--run-dir", str(tmp_path / "run"),
            "--release", __version__,
            "--backend", backend,
            "--skip-eval", "--skip-plots",
            "--allow-dirty-repo",
        ] + extra_args,
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 2, output
    assert "Refusing to provision cloud compute" in output
    assert "--confirm-provision" in output


def test_gcp_dry_run_prints_concrete_commands_and_plan_hint(tmp_path):
    run_dir = tmp_path / "gcp-run"
    result = subprocess.run(
        [
            "bash", str(WORKFLOW_SCRIPT),
            "--run-dir", str(run_dir),
            "--release", "2.3.0",
            "--backend", "gcp",
            "--gcp-project", "my-proj",
            "--gcp-zone", "us-central1-a",
            "--gcp-fallback-zones", "us-central1-b,us-central1-c",
            "--gpu", "A100,H100",
            "--min-gpus", "2",
            "--min-cpu", "16",
            "--min-memory", "128",
            "--local-nvme-gb", "375",
            "--gcp-spot",
            "--gcp-spot-fallback-to-on-demand",
            "--worker-lifetime-seconds", "7200",
            "--archive-bucket", "gs://mhcflurry-exp",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    output = result.stdout + result.stderr
    assert "Dry-run preview: live runs on --backend gcp require --confirm-provision." in output
    assert "runplz plan gcp" in output
    assert "RUNPLZ_GCP_PROJECT=my-proj" in output
    assert "RUNPLZ_GCP_ZONE=us-central1-a" in output
    # bash ``printf '%q'`` escapes commas on macOS/GNU bash.
    unescaped = output.replace("\\,", ",")
    assert "RUNPLZ_GCP_FALLBACK_ZONES=us-central1-b,us-central1-c" in unescaped
    assert "RUNPLZ_GPU=A100,H100" in unescaped
    assert "RUNPLZ_NUM_GPUS=2" in output
    assert "RUNPLZ_LOCAL_NVME_GB=375" in output
    assert "RUNPLZ_GCP_SPOT=1" in output
    assert "--worker-lifetime-seconds 7200" in output
    assert "runplz gcp --outputs-dir" in output
    assert "runplz experiments publish" in output
    assert "--bucket gs://mhcflurry-exp" in output


def test_aws_modal_and_slurm_dry_runs(tmp_path):
    aws = subprocess.run(
        [
            "bash", str(WORKFLOW_SCRIPT),
            "--run-dir", str(tmp_path / "aws-run"),
            "--release", "2.3.0",
            "--backend", "aws",
            "--aws-region", "us-east-1",
            "--aws-key-name", "my-key",
            "--aws-spot",
            "--on-finish", "stop",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    aws_out = aws.stdout + aws.stderr
    assert "RUNPLZ_AWS_REGION=us-east-1" in aws_out
    assert "RUNPLZ_AWS_KEY_NAME=my-key" in aws_out
    assert "RUNPLZ_AWS_ON_FINISH=stop" in aws_out
    assert "RUNPLZ_AWS_SPOT=1" in aws_out
    assert "runplz aws --outputs-dir" in aws_out

    modal = subprocess.run(
        [
            "bash", str(WORKFLOW_SCRIPT),
            "--run-dir", str(tmp_path / "modal-run"),
            "--release", "2.3.0",
            "--backend", "modal",
            "--detach",
            "--modal-volume", "mhcflurry-vol",
            "--modal-release-out", "/out/runs/2.3.0",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    modal_out = modal.stdout + modal.stderr
    assert "RUNPLZ_MIN_DISK=none" in modal_out
    assert "RUNPLZ_OUTPUT_VOLUME=mhcflurry-vol" in modal_out
    assert "MHCFLURRY_RELEASE_OUT=/out/runs/2.3.0" in modal_out
    assert "runplz modal --outputs-dir" in modal_out
    assert "--detach" in modal_out
    assert "runplz collect --outputs-dir" in modal_out

    slurm = subprocess.run(
        [
            "bash", str(WORKFLOW_SCRIPT),
            "--run-dir", str(tmp_path / "slurm-run"),
            "--release", "2.3.0",
            "--backend", "slurm",
            "--slurm-host", "login.cluster.edu",
            "--slurm-gpu-partition", "a100-gpu",
            "--slurm-account", "bio-lab",
            "--slurm-runtime", "apptainer",
            "--detach",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    slurm_out = slurm.stdout + slurm.stderr
    assert "RUNPLZ_SLURM_HOST=login.cluster.edu" in slurm_out
    assert "RUNPLZ_SLURM_GPU_PARTITION=a100-gpu" in slurm_out
    assert "RUNPLZ_SLURM_ACCOUNT=bio-lab" in slurm_out
    assert "runplz slurm --outputs-dir" in slurm_out
    assert "--host login.cluster.edu" in slurm_out
    assert "--detach" in slurm_out


@pytest.mark.parametrize(
    ("args", "expected_error"),
    [
        (["--backend", "gcloud"], "use --backend gcp"),
        (["--backend", "gcp"], "--gcp-project"),
        (["--backend", "gcp", "--gcp-project", "p"], "--gcp-zone"),
        (
            ["--backend", "gcp", "--gcp-project", "p", "--gcp-zone", "us-central1-a", "--detach"],
            "--gcp-outputs-uri",
        ),
        (["--backend", "aws"], "--aws-region"),
        (["--backend", "aws", "--aws-region", "us-east-1"], "--aws-key-name"),
        (
            ["--backend", "aws", "--aws-region", "us-east-1", "--aws-key-name", "k", "--detach"],
            "--detach is supported only",
        ),
        (["--backend", "modal", "--detach"], "--modal-volume"),
        (
            [
                "--backend", "modal", "--detach", "--modal-volume", "v",
                "--deploy-mode", "dry-run",
            ],
            "--detach cannot be combined with --deploy-mode",
        ),
        (
            [
                "--backend", "slurm", "--no-sync-remote-output",
                "--skip-eval", "--skip-plots",
            ],
            "--no-sync-remote-output applies only to ssh and brev-*",
        ),
        (
            ["--backend", "slurm", "--worker-lifetime-seconds", "3600"],
            "--worker-lifetime-seconds is supported only for --backend gcp",
        ),
    ],
)
def test_backend_validation_rejects_misconfigured_invocations(
    tmp_path, args, expected_error
):
    result = subprocess.run(
        [
            "bash", str(WORKFLOW_SCRIPT),
            "--run-dir", str(tmp_path / "bad-run"),
            "--release", "2.3.0",
            "--dry-run",
        ] + args,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert expected_error in result.stdout + result.stderr


def test_launcher_loads_with_gcp_and_slurm_configs(monkeypatch):
    _make_fake_runplz(monkeypatch)
    monkeypatch.setenv("RUNPLZ_GPU", "A100,L4")
    monkeypatch.setenv("RUNPLZ_NUM_GPUS", "2")
    monkeypatch.setenv("RUNPLZ_GCP_PROJECT", "proj")
    monkeypatch.setenv("RUNPLZ_GCP_ZONE", "us-central1-a")
    monkeypatch.setenv("RUNPLZ_OUTPUT_URI", "gs://bucket/runs")
    monkeypatch.setenv("RUNPLZ_SLURM_PARTITION", "gpu")
    spec = importlib.util.spec_from_file_location(
        "launcher_multibackend_test", str(LAUNCHER_SCRIPT)
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.app.gcp_config[1]["project"] == "proj"
    assert module.app.slurm_config[1]["partition"] == "gpu"
    assert module.app.function_options["gpu"] == ["A100", "L4"]
    assert module.app.function_options["min_gpus"] == 2
    assert module.app.function_options["outputs"] == "gs://bucket/runs"


def test_detached_modal_submission_with_confirm_provision_exits_after_submit(tmp_path):
    fake_venv = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", str(fake_venv)], check=True)
    py = fake_venv / "bin" / "python"
    site = fake_venv / "lib" / ("python%d.%d" % sys.version_info[:2]) / "site-packages"
    (site / "runplz").mkdir(parents=True)
    (site / "runplz-5.35.1.dist-info").mkdir()
    (site / "runplz" / "__init__.py").write_text('__version__ = "5.35.1"\n')
    (site / "runplz-5.35.1.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: runplz\nVersion: 5.35.1\n"
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls_log = tmp_path / "runplz_calls.log"
    fake_runplz = fake_bin / "runplz"
    fake_runplz.write_text(
        "#!%s\n"
        "import os, sys\n"
        "with open(os.environ['CALLS_LOG'], 'a') as fd:\n"
        "    fd.write(' '.join(sys.argv[1:]) + '\\n')\n"
        "    fd.write('DISK=' + os.environ.get('RUNPLZ_MIN_DISK', '') + '\\n')\n"
        "    fd.write('VOL=' + os.environ.get('RUNPLZ_OUTPUT_VOLUME', '') + '\\n')\n"
        % py
    )
    fake_runplz.chmod(0o755)

    env = dict(os.environ)
    env["PATH"] = "%s:%s" % (fake_bin, env["PATH"])
    env["CALLS_LOG"] = str(calls_log)
    run_dir = tmp_path / "modal-live"
    result = subprocess.run(
        [
            "bash", str(WORKFLOW_SCRIPT),
            "--run-dir", str(run_dir),
            "--release", __version__,
            "--backend", "modal",
            "--detach",
            "--modal-volume", "mhcflurry-vol",
            "--confirm-provision",
            "--allow-dirty-repo",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    output = result.stdout + result.stderr
    assert "Detached modal submission complete" in output
    assert "runplz collect --outputs-dir %s" % run_dir in output
    recorded = calls_log.read_text()
    assert "modal --outputs-dir %s" % run_dir in recorded
    assert "--detach" in recorded
    assert "DISK=none" in recorded
    assert "VOL=mhcflurry-vol" in recorded


def test_attached_slurm_and_gcp_produce_consumable_local_run_dir(tmp_path):
    """Attached Slurm and GCP runs produce a local run_dir consumed unchanged."""
    from .test_cli import _write_minimal_deployable_run

    fake_venv = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", str(fake_venv)], check=True)
    py = fake_venv / "bin" / "python"
    site = fake_venv / "lib" / ("python%d.%d" % sys.version_info[:2]) / "site-packages"
    (site / "runplz").mkdir(parents=True)
    (site / "runplz-5.35.1.dist-info").mkdir()
    (site / "runplz" / "__init__.py").write_text('__version__ = "5.35.1"\n')
    (site / "runplz-5.35.1.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: runplz\nVersion: 5.35.1\n"
    )

    # Pre-seed a template artifact tree that the stubbed runplz copies into
    # --outputs-dir, simulating attached artifact collection.
    template_dir = tmp_path / "template-artifacts"
    _write_minimal_deployable_run(template_dir)

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_runplz = fake_bin / "runplz"
    fake_runplz.write_text(
        "#!%s\n"
        "import os, pathlib, shutil, sys\n"
        "argv = sys.argv[1:]\n"
        "out_dir = pathlib.Path(argv[argv.index('--outputs-dir') + 1])\n"
        "shutil.copytree(os.environ['TEMPLATE_DIR'], out_dir, dirs_exist_ok=True)\n"
        "wf_id = os.environ['MHCFLURRY_RELEASE_WORKFLOW_ID']\n"
        "for info in out_dir.rglob('info.txt'):\n"
        "    text = info.read_text().replace('test-training-workflow', wf_id)\n"
        "    info.write_text(text)\n"
        % py
    )
    fake_runplz.chmod(0o755)

    env = dict(os.environ)
    env["PATH"] = "%s:%s" % (fake_bin, env["PATH"])
    env["TEMPLATE_DIR"] = str(template_dir)

    for backend, extra in (
        ("slurm", ["--slurm-partition", "gpu"]),
        (
            "gcp",
            [
                "--gcp-project", "demo-proj",
                "--gcp-zone", "us-central1-a",
                "--confirm-provision",
            ],
        ),
    ):
        run_dir = tmp_path / ("attached-" + backend)
        result = subprocess.run(
            [
                "bash", str(WORKFLOW_SCRIPT),
                "--run-dir", str(run_dir),
                "--release", __version__,
                "--backend", backend,
                "--skip-eval",
                "--skip-plots",
                "--deploy-mode", "dry-run",
                "--allow-dirty-repo",
            ] + extra,
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        output = result.stdout + result.stderr
        assert (run_dir / "release_provenance.json").is_file()
        assert "deploy_trained_models.sh" in output
        assert (run_dir / "affinity/models.combined/info.txt").is_file()
        assert (run_dir / "presentation/models/info.txt").is_file()



def test_baked_environment_and_placement(tmp_path):
    runplz = pytest.importorskip("runplz", minversion="5.35.1")
    from runplz.readiness import NativeEnvironment

    path = tmp_path / "baked.json"
    baked = runplz.BakedEnvironment.for_gcp(
        "project", NativeEnvironment("image", "123", "/usr/bin/python"))
    path.write_text(baked.to_json())
    env = {"RUNPLZ_GCP_PROJECT": "project", "RUNPLZ_GCP_ZONE": "us-central1-a",
           "RUNPLZ_GCP_FALLBACK_ZONES": "us-central1-b", "RUNPLZ_GCP_CAPACITY_WAIT_SECONDS": "60",
           "RUNPLZ_GCP_BAKED_ENVIRONMENT": str(path)}
    config = cloud_training.gcp_config_from_env(env)
    assert config.native_environment == baked.native_environment
    assert not config.use_docker
    assert config.placement_policy.capacity_wait_seconds == 60
    assert config.placement_policy.rotate_zones
    with pytest.raises(ValueError, match="expected slurm"):
        cloud_training.slurm_config_from_env({"RUNPLZ_SLURM_BAKED_ENVIRONMENT": str(path)})
    path.write_text(runplz.BakedEnvironment.for_slurm("/tmp/model.sif").to_json())
    assert cloud_training.slurm_config_from_env(
        {"RUNPLZ_SLURM_BAKED_ENVIRONMENT": str(path)}).image_uri == "/tmp/model.sif"
    path.write_text(runplz.BakedEnvironment.for_aws("ami-0123456789abcdef0", "us-east-1").to_json())
    env = {"RUNPLZ_AWS_REGION": "us-east-1", "RUNPLZ_AWS_KEY_NAME": "test",
           "RUNPLZ_AWS_BAKED_ENVIRONMENT": str(path)}
    assert cloud_training.aws_config_from_env(env).ami == "ami-0123456789abcdef0"
    with pytest.raises(ValueError, match="only one"):
        cloud_training.aws_config_from_env(dict(env, RUNPLZ_AWS_AMI="ami-abcd"))


@pytest.mark.parametrize("backend", ["modal", "slurm"])
def test_detached_controller_preserves_resources_and_handle(monkeypatch, tmp_path, backend):
    runplz = pytest.importorskip("runplz", minversion="5.35.1")
    from runplz.teardown import is_async_teardown_active

    monkeypatch.setenv("RUNPLZ_BACKEND", backend)
    monkeypatch.setenv("MHCFLURRY_CONTROLLER_DIR", str(tmp_path))
    monkeypatch.setenv(f"RUNPLZ_{backend.upper()}_DETACH", "1")
    monkeypatch.setenv("RUNPLZ_MIN_DISK", "none" if backend == "modal" else "512")
    spec = importlib.util.spec_from_file_location("training_launcher", LAUNCHER_SCRIPT)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    monkeypatch.setattr(launcher, "validate_local_release_source", lambda repo: None)
    calls = []

    def submit(function):
        assert is_async_teardown_active()
        calls.append(function)
        return {"run_id": "test-run"}

    monkeypatch.setattr(type(launcher.train_release_full), "remote", submit)
    launcher.main()
    assert not is_async_teardown_active()
    assert len(calls) == 1
    function, = calls
    assert function.min_cpu == launcher.MIN_CPU
    assert function.min_memory == launcher.MIN_MEMORY
    assert function.min_disk == launcher.MIN_DISK
    assert function.env["MHCFLURRY_STATUS_BACKEND"] == backend
    assert runplz.ControllerHandle.load(tmp_path).run_id == "test-run"
