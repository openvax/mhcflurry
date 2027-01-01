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

"""Shared runplz cloud and HPC training helpers for MHCflurry workflows.

This module centralizes container image construction, resource specs, backend
configuration, and offline backend discovery on top of the ``runplz`` 5.x API.
Importing this module does not require ``runplz`` or PyTorch; ``runplz`` is
loaded lazily when building an ``App``/``Image`` or probing backend readiness.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import re
from typing import Any


MIN_RUNPLZ_VERSION = "5.35.1"
MAX_RUNPLZ_MAJOR = 6
RUNPLZ_VERSION_SPEC = "runplz>=%s,<%d" % (MIN_RUNPLZ_VERSION, MAX_RUNPLZ_MAJOR)

DEFAULT_TRAINING_IMAGE = "pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime"
DEFAULT_APT_PACKAGES = (
    "python-is-python3",
    "bzip2",
    "wget",
    "rsync",
    "build-essential",
    "git",
    "libhdf5-dev",
    "libxml2-dev",
    "libxslt1-dev",
    "procps",
)
MODAL_EXTRA_PIP_PACKAGES = ("pyarrow", "pypdf", "reportlab")

TRUE_ENV_VALUES = frozenset({"1", "true", "yes", "on"})
FALSE_ENV_VALUES = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True)
class BackendSpec:
    """Metadata describing one retraining execution backend.

    Attributes
    ----------
    name : str
        Backend name passed to ``--backend`` in the release workflow.
    lifecycle : str
        One of ``"existing"`` (no resource creation), ``"provisioned"``
        (creates billed cloud compute), or ``"scheduler"`` (submits an HPC
        batch job).
    runplz_backend : str or None
        Underlying ``runplz`` backend name, or ``None`` for direct local/SSH
        shell execution.
    requires_provision_opt_in : bool
        Whether live runs require ``--confirm-provision`` to prevent
        accidental cloud spend.
    supports_detach : bool
        Whether ``--detach`` submission is supported.
    default_on_finish : str or None
        Default post-run instance lifecycle policy, if applicable.
    summary : str
        Short description shown in help and backend listings.
    auth_requirements : str
        Required local CLI tools and credential setup.
    """

    name: str
    lifecycle: str
    runplz_backend: str | None
    requires_provision_opt_in: bool
    supports_detach: bool
    default_on_finish: str | None
    summary: str
    auth_requirements: str


BACKEND_SPECS: tuple[BackendSpec, ...] = (
    BackendSpec(
        name="local",
        lifecycle="existing",
        runplz_backend=None,
        requires_provision_opt_in=False,
        supports_detach=False,
        default_on_finish=None,
        summary="Run directly in the current checkout on this machine.",
        auth_requirements="Local Python/PyTorch environment; no cloud credentials.",
    ),
    BackendSpec(
        name="ssh",
        lifecycle="existing",
        runplz_backend=None,
        requires_provision_opt_in=False,
        supports_detach=False,
        default_on_finish="leave",
        summary="Run in a specific remote checkout over SSH and rsync outputs back.",
        auth_requirements="ssh/rsync access to --remote host (keys or ~/.ssh/config).",
    ),
    BackendSpec(
        name="brev-existing",
        lifecycle="existing",
        runplz_backend="brev",
        requires_provision_opt_in=False,
        supports_detach=False,
        default_on_finish="leave",
        summary="Run on an already-existing named Brev instance via runplz.",
        auth_requirements="runplz>=5.35.1, brev CLI (`brev login`), ssh, rsync.",
    ),
    BackendSpec(
        name="brev-provision",
        lifecycle="provisioned",
        runplz_backend="brev",
        requires_provision_opt_in=True,
        supports_detach=False,
        default_on_finish="stop",
        summary="Select or create a Brev GPU instance via runplz, then stop/delete/leave.",
        auth_requirements="runplz>=5.35.1, brev CLI (`brev login`), ssh, rsync.",
    ),
    BackendSpec(
        name="gcp",
        lifecycle="provisioned",
        runplz_backend="gcp",
        requires_provision_opt_in=True,
        supports_detach=True,
        default_on_finish="delete",
        summary="Provision a Google Cloud Compute Engine GPU VM via runplz gcp.",
        auth_requirements="runplz>=5.35.1, gcloud CLI (`gcloud auth login`), ssh, rsync.",
    ),
    BackendSpec(
        name="aws",
        lifecycle="provisioned",
        runplz_backend="aws",
        requires_provision_opt_in=True,
        supports_detach=False,
        default_on_finish="delete",
        summary="Provision an AWS EC2 GPU instance via runplz aws.",
        auth_requirements="runplz>=5.35.1, aws CLI credentials, EC2 key pair, ssh, rsync.",
    ),
    BackendSpec(
        name="modal",
        lifecycle="provisioned",
        runplz_backend="modal",
        requires_provision_opt_in=True,
        supports_detach=True,
        default_on_finish=None,
        summary="Run in a managed Modal GPU container via runplz modal.",
        auth_requirements="runplz>=5.35.1, Modal token (`modal setup` or MODAL_TOKEN_*).",
    ),
    BackendSpec(
        name="slurm",
        lifecycle="scheduler",
        runplz_backend="slurm",
        requires_provision_opt_in=False,
        supports_detach=True,
        default_on_finish=None,
        summary="Submit an HPC Slurm batch job locally or over SSH via runplz slurm.",
        auth_requirements="runplz>=5.35.1, sbatch/squeue/sacct locally or via --slurm-host SSH.",
    ),
)

BACKEND_SPECS_BY_NAME: dict[str, BackendSpec] = {
    spec.name: spec for spec in BACKEND_SPECS
}


@dataclass(frozen=True)
class CloudResourceSpec:
    """Portable compute resource minimums mapped onto ``@app.function(...)``.

    Parameters
    ----------
    gpu : str, list of str, or None
        Requested GPU model or ordered fallback list (e.g. ``"A100"`` or
        ``["A100", "H100"]``). ``None`` requests CPU-only execution.
    min_gpus : int or None
        Minimum GPU count when ``gpu`` is set.
    min_gpu_memory : int or None
        Minimum VRAM per GPU in GB when ``gpu`` is set.
    min_cpu : int or None
        Minimum vCPU count.
    min_memory : int or None
        Minimum host RAM in GB.
    min_disk : int or None
        Minimum boot/root disk in GB. Ignored on backends without disk sizing
        such as Modal.
    local_nvme_gb : int or None
        Optional ephemeral local NVMe scratch size in GB (mounted at
        ``$RUNPLZ_SCRATCH``).
    timeout_seconds : int
        Function timeout in seconds (defaults to 24 hours so Modal accepts it).
    """

    gpu: str | tuple[str, ...] | None = "A100"
    min_gpus: int | None = 4
    min_gpu_memory: int | None = 35
    min_cpu: int | None = 32
    min_memory: int | None = 300
    min_disk: int | None = 1000
    local_nvme_gb: int | None = None
    timeout_seconds: int = 24 * 60 * 60

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] = os.environ,
    ) -> CloudResourceSpec:
        """Build a :class:`CloudResourceSpec` from ``RUNPLZ_*`` env vars.

        Parameters
        ----------
        environ : mapping of str to str, optional
            Environment mapping (defaults to ``os.environ``).

        Returns
        -------
        CloudResourceSpec
        """
        raw_gpu = environ.get("RUNPLZ_GPU", "A100")
        gpu = parse_gpu_spec(raw_gpu)
        min_gpus = (
            parse_env_int(environ, "RUNPLZ_NUM_GPUS", default=4)
            if gpu is not None
            else None
        )
        min_gpu_memory = (
            parse_env_int(environ, "RUNPLZ_MIN_GPU_MEMORY", default=35)
            if gpu is not None
            else None
        )
        min_cpu = parse_env_int(environ, "RUNPLZ_MIN_CPU", default=32)
        min_memory = parse_env_int(environ, "RUNPLZ_MIN_MEMORY", default=300)
        raw_disk = environ.get("RUNPLZ_MIN_DISK", "1000").strip()
        if raw_disk.lower() in {"", "none", "null"}:
            min_disk = None
        else:
            min_disk = int(raw_disk)
        backend_hint = environ.get("RUNPLZ_BACKEND", "").strip().lower()
        if backend_hint == "modal":
            min_disk = None
        local_nvme_gb = parse_env_int(environ, "RUNPLZ_LOCAL_NVME_GB", default=None)
        timeout_seconds = parse_env_int(
            environ,
            "RUNPLZ_TIMEOUT_SECONDS",
            default=24 * 60 * 60,
        )
        assert timeout_seconds is not None
        return cls(
            gpu=gpu,
            min_gpus=min_gpus,
            min_gpu_memory=min_gpu_memory,
            min_cpu=min_cpu,
            min_memory=min_memory,
            min_disk=min_disk,
            local_nvme_gb=local_nvme_gb,
            timeout_seconds=timeout_seconds,
        )

    def to_function_kwargs(
        self,
        *,
        image: Any,
        env: Mapping[str, str] | None = None,
        volumes: Mapping[str, Any] | None = None,
        outputs: Any = None,
        backend: str | None = None,
    ) -> dict[str, Any]:
        """Return keyword arguments for ``@app.function(...)``.

        Parameters
        ----------
        image : runplz.Image
            Container image specification.
        env : mapping, optional
            Environment variables passed to the remote worker.
        volumes : mapping, optional
            Volume mounts (e.g. ``{"/out": "my-modal-volume"}``).
        outputs : object, optional
            Optional ``runplz`` output destination URI or spec (for detached
            GCP runs or object-store publication).
        backend : str, optional
            Optional target backend hint. ``"modal"`` clears ``min_disk``.

        Returns
        -------
        dict
        """
        gpu_arg: str | list[str] | None
        if isinstance(self.gpu, tuple):
            gpu_arg = list(self.gpu)
        else:
            gpu_arg = self.gpu

        effective_disk = None if backend == "modal" else self.min_disk
        kwargs: dict[str, Any] = {
            "image": image,
            "min_cpu": self.min_cpu,
            "min_memory": self.min_memory,
            "min_disk": effective_disk,
            "timeout": self.timeout_seconds,
        }
        if gpu_arg is not None:
            kwargs["gpu"] = gpu_arg
            kwargs["min_gpus"] = self.min_gpus
            kwargs["min_gpu_memory"] = self.min_gpu_memory
        if self.local_nvme_gb is not None:
            kwargs["local_nvme_gb"] = self.local_nvme_gb
        if volumes:
            kwargs["volumes"] = dict(volumes)
        else:
            kwargs["volumes"] = {}
        if outputs is not None:
            kwargs["outputs"] = outputs
        if env is not None:
            kwargs["env"] = dict(env)
        return kwargs


def parse_env_bool(
    environ: Mapping[str, str],
    name: str,
    default: bool = False,
) -> bool:
    """Parse a boolean environment variable strictly.

    Parameters
    ----------
    environ : mapping of str to str
        Environment variable mapping.
    name : str
        Variable name.
    default : bool, optional
        Value returned when ``name`` is absent or unset.

    Returns
    -------
    bool
    """
    value = environ.get(name)
    if value is None or not value.strip():
        return default
    normalized = value.strip().lower()
    if normalized in TRUE_ENV_VALUES:
        return True
    if normalized in FALSE_ENV_VALUES:
        return False
    raise ValueError(
        "%s must be one of %s or %s; got %r"
        % (name, sorted(TRUE_ENV_VALUES), sorted(FALSE_ENV_VALUES), value)
    )


def parse_env_int(
    environ: Mapping[str, str],
    name: str,
    default: int | None = None,
) -> int | None:
    """Parse an optional integer environment variable.

    Parameters
    ----------
    environ : mapping of str to str
        Environment variable mapping.
    name : str
        Variable name.
    default : int or None, optional
        Returned when ``name`` is absent or blank.

    Returns
    -------
    int or None
    """
    value = environ.get(name)
    if value is None or not value.strip():
        return default
    return int(value.strip())


def parse_env_csv(
    environ: Mapping[str, str],
    name: str,
    default: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Parse a comma-separated environment variable into a tuple of strings.

    Parameters
    ----------
    environ : mapping of str to str
        Environment variable mapping.
    name : str
        Variable name.
    default : tuple of str, optional
        Value returned when ``name`` is absent.

    Returns
    -------
    tuple of str
    """
    value = environ.get(name)
    if value is None:
        return default
    if not value.strip():
        return ()
    return tuple(item.strip() for item in value.split(",") if item.strip())


def parse_gpu_spec(value: str | None) -> str | tuple[str, ...] | None:
    """Parse a GPU spec string supporting ``none`` and ordered fallback lists.

    Parameters
    ----------
    value : str or None
        Single GPU name (``"A100"``), comma-separated preference order
        (``"A100,H100,L4"``), or ``"none"`` / empty for CPU-only.

    Returns
    -------
    str, tuple of str, or None
    """
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in {"none", "null", "cpu"}:
        return None
    items = tuple(item.strip() for item in cleaned.split(",") if item.strip())
    if not items:
        return None
    if len(items) == 1:
        return items[0]
    return items


def parse_version_tuple(version_str: str) -> tuple[int, ...]:
    """Parse the numeric release tuple of a PEP 440 version string.

    Parameters
    ----------
    version_str : str
        Version string such as ``"5.35.1"``.

    Returns
    -------
    tuple of int
    """
    match = re.match(r"^\s*(\d+(?:\.\d+)*)", str(version_str))
    if not match:
        raise ValueError("Invalid version string: %r" % (version_str,))
    return tuple(int(part) for part in match.group(1).split("."))


def validate_runplz_version(
    actual_version: str,
    *,
    min_version: str = MIN_RUNPLZ_VERSION,
    max_major: int = MAX_RUNPLZ_MAJOR,
    exact_version: str | None = None,
) -> None:
    """Validate an installed ``runplz`` version against MHCflurry's floor.

    Parameters
    ----------
    actual_version : str
        Installed ``runplz`` version string.
    min_version : str, optional
        Inclusive minimum version (default ``5.35.1``).
    max_major : int, optional
        Exclusive major upper bound (default ``6``).
    exact_version : str, optional
        When provided, require exact string equality instead of range check.

    Raises
    ------
    ValueError
        If ``actual_version`` does not satisfy the requirement.
    """
    if exact_version is not None:
        if actual_version != exact_version:
            raise ValueError(
                "runplz version mismatch: required %s, found %s"
                % (exact_version, actual_version)
            )
        return

    actual_tuple = parse_version_tuple(actual_version)
    min_tuple = parse_version_tuple(min_version)
    width = max(len(actual_tuple), len(min_tuple), 3)
    padded_actual = actual_tuple + (0,) * (width - len(actual_tuple))
    padded_min = min_tuple + (0,) * (width - len(min_tuple))
    if padded_actual < padded_min or padded_actual[0] >= max_major:
        raise ValueError(
            "runplz version %s is outside supported range >=%s,<%d. "
            "Install or upgrade with `pip install 'mhcflurry[cloud]'` "
            "(or `pip install 'runplz>=%s,<%d'`)."
            % (actual_version, min_version, max_major, min_version, max_major)
        )


def import_runplz() -> Any:
    """Import ``runplz`` lazily with an actionable installation error.

    Returns
    -------
    module
        The imported ``runplz`` module.
    """
    try:
        return importlib.import_module("runplz")
    except ImportError as exc:
        raise ImportError(
            "runplz is required for cloud and HPC training backends. "
            "Install it with `pip install 'mhcflurry[cloud]'` "
            "(or `pip install '%s'`)." % RUNPLZ_VERSION_SPEC
        ) from exc


def build_training_image(
    *,
    base_image: str | None = None,
    runplz_requirement: str = RUNPLZ_VERSION_SPEC,
    apt_packages: Sequence[str] = DEFAULT_APT_PACKAGES,
    pip_packages: Sequence[str] = ("pypdf",),
    install_local_dir: str | None = ".",
    editable: bool = True,
    environ: Mapping[str, str] = os.environ,
) -> Any:
    """Construct the standard ``runplz.Image`` used by MHCflurry launchers.

    Parameters
    ----------
    base_image : str, optional
        OCI base image reference. Defaults to ``RUNPLZ_IMAGE`` env var or
        :data:`DEFAULT_TRAINING_IMAGE`.
    runplz_requirement : str, optional
        PEP 508 requirement installed in the worker image so remote bootstrap
        matches the driver (default ``"runplz>=5.35.1,<6"``).
    apt_packages : sequence of str, optional
        Debian/Ubuntu system packages installed in the container image.
    pip_packages : sequence of str, optional
        Additional Python packages installed alongside ``runplz``.
    install_local_dir : str or None, optional
        Repository path installed into the image (default ``"."``).
    editable : bool, optional
        Whether ``pip_install_local_dir`` uses editable mode.
    environ : mapping, optional
        Environment mapping for resolving default ``RUNPLZ_IMAGE``.

    Returns
    -------
    runplz.Image
    """
    runplz = import_runplz()
    registry_image = (
        base_image
        or environ.get("RUNPLZ_IMAGE", "").strip()
        or DEFAULT_TRAINING_IMAGE
    )
    image = runplz.Image.from_registry(registry_image)
    if apt_packages:
        image = image.apt_install(*apt_packages)
    packages: list[str] = []
    if runplz_requirement:
        packages.append(runplz_requirement)
    packages.extend(pip_packages)
    if packages:
        image = image.pip_install(*packages)
    if install_local_dir:
        image = image.pip_install_local_dir(install_local_dir, editable=editable)
    return image


def resolve_runplz_config_class(runplz_module: Any, name: str) -> Any:
    """Resolve a ``*Config`` class from ``runplz`` or ``runplz.config``.

    Parameters
    ----------
    runplz_module : module
        Imported ``runplz`` module.
    name : str
        Config class name (for example ``"GcpConfig"``).

    Returns
    -------
    type
    """
    cls = getattr(runplz_module, name, None)
    if cls is not None:
        return cls
    config_mod = importlib.import_module("runplz.config")
    return getattr(config_mod, name)


def brev_config_from_env(environ: Mapping[str, str] = os.environ) -> Any:
    """Build ``runplz.BrevConfig`` from ``RUNPLZ_BREV_*`` environment variables.

    Parameters
    ----------
    environ : mapping of str to str, optional
        Environment mapping.

    Returns
    -------
    runplz.BrevConfig
    """
    runplz = import_runplz()
    brev_cls = resolve_runplz_config_class(runplz, "BrevConfig")
    return brev_cls(
        auto_create_instances=parse_env_bool(
            environ, "RUNPLZ_BREV_AUTO_CREATE", default=False
        ),
        instance_type=(
            environ.get("RUNPLZ_BREV_INSTANCE_TYPE")
            or environ.get("BREV_INSTANCE_TYPE")
            or None
        ),
        mode=environ.get("RUNPLZ_BREV_MODE", "container"),
        on_finish=environ.get("RUNPLZ_BREV_ON_FINISH", "leave"),
        max_runtime_seconds=parse_env_int(
            environ, "RUNPLZ_BREV_MAX_RUNTIME_SECONDS", default=None
        ),
        ssh_ready_wait_seconds=parse_env_int(
            environ, "RUNPLZ_BREV_SSH_READY_WAIT_SECONDS", default=2400
        ),
        instance_type_fallback_count=parse_env_int(
            environ, "RUNPLZ_BREV_INSTANCE_TYPE_FALLBACK_COUNT", default=3
        ),
        exclude_providers=parse_env_csv(
            environ, "RUNPLZ_BREV_EXCLUDE_PROVIDERS", ("oci",)
        ),
    )


def baked_environment_from_env(backend: str, environ: Mapping[str, str] = os.environ) -> Any:
    """Load a provider-specific runplz bake receipt from the driver.

    Parameters
    ----------
    backend : str
        Target provider (gcp, aws or slurm).
    environ : mapping, optional
        Driver environment with RUNPLZ_<PROVIDER>_BAKED_ENVIRONMENT.

    Returns
    -------
    runplz.BakedEnvironment or None
        The explicit artifact, validated before provisioning.
    """
    key = f"RUNPLZ_{backend.upper()}_BAKED_ENVIRONMENT"
    filename = environ.get(key, "").strip()
    if not filename:
        return None
    baked = import_runplz().BakedEnvironment.from_json(Path(filename).read_text())
    if baked.backend != backend:
        raise ValueError(f"{key} describes {baked.backend}, expected {backend}")
    if backend == "gcp" and not baked.native_environment:
        raise ValueError(f"{key} requires a native environment")
    conflict = {"aws": "RUNPLZ_AWS_AMI", "slurm": "RUNPLZ_SLURM_IMAGE_URI"}.get(backend)
    if conflict and environ.get(conflict, "").strip():
        raise ValueError(f"Choose only one of {key} and {conflict}")
    return baked


def gcp_config_from_env(environ: Mapping[str, str] = os.environ) -> Any:
    """Build ``runplz.GcpConfig`` when GCP environment settings are provided.

    Returns ``None`` when neither ``RUNPLZ_GCP_PROJECT`` nor
    ``RUNPLZ_GCP_ZONE`` is set so non-GCP runs stay completely offline.

    Parameters
    ----------
    environ : mapping of str to str, optional
        Environment mapping.

    Returns
    -------
    runplz.GcpConfig or None
    """
    project = environ.get("RUNPLZ_GCP_PROJECT", "").strip()
    zone = environ.get("RUNPLZ_GCP_ZONE", "").strip()
    if not project and not zone:
        return None
    if not project or not zone:
        raise ValueError(
            "Both RUNPLZ_GCP_PROJECT and RUNPLZ_GCP_ZONE are required for "
            "GCP execution."
        )
    runplz = import_runplz()
    gcp_cls = resolve_runplz_config_class(runplz, "GcpConfig")
    kwargs: dict[str, Any] = {
        "project": project,
        "zone": zone,
        "fallback_zones": parse_env_csv(environ, "RUNPLZ_GCP_FALLBACK_ZONES"),
        "machine_type": environ.get("RUNPLZ_GCP_MACHINE_TYPE", "").strip() or None,
        "accelerator": environ.get("RUNPLZ_GCP_ACCELERATOR", "").strip() or None,
        "boot_disk_gb": parse_env_int(environ, "RUNPLZ_GCP_BOOT_DISK_GB"),
        "boot_disk_type": environ.get("RUNPLZ_GCP_BOOT_DISK_TYPE", "").strip() or None,
        "network": environ.get("RUNPLZ_GCP_NETWORK", "").strip() or None,
        "subnet": environ.get("RUNPLZ_GCP_SUBNET", "").strip() or None,
        "no_address": parse_env_bool(environ, "RUNPLZ_GCP_NO_ADDRESS", default=False),
        "service_account": environ.get("RUNPLZ_GCP_SERVICE_ACCOUNT", "").strip() or None,
        "spot": parse_env_bool(environ, "RUNPLZ_GCP_SPOT", default=False),
        "spot_fallback_to_on_demand": parse_env_bool(
            environ, "RUNPLZ_GCP_SPOT_FALLBACK_TO_ON_DEMAND", default=False
        ),
        "capacity_wait_seconds": parse_env_int(
            environ, "RUNPLZ_GCP_CAPACITY_WAIT_SECONDS", default=0
        ),
        "on_finish": environ.get("RUNPLZ_GCP_ON_FINISH", "delete").strip() or "delete",
        "detach": parse_env_bool(environ, "RUNPLZ_GCP_DETACH", default=False),
        "discard_outputs": parse_env_bool(
            environ, "RUNPLZ_GCP_DISCARD_OUTPUTS", default=False
        ),
        "max_runtime_seconds": parse_env_int(
            environ, "RUNPLZ_GCP_MAX_RUNTIME_SECONDS"
        ),
        "ssh_ready_wait_seconds": parse_env_int(
            environ, "RUNPLZ_GCP_SSH_READY_WAIT_SECONDS", default=1800
        ),
        "dry_run": parse_env_bool(environ, "RUNPLZ_GCP_DRY_RUN", default=False),
    }
    if kwargs["fallback_zones"] or kwargs["capacity_wait_seconds"]:
        kwargs["placement_policy"] = runplz.PlacementPolicy(
            capacity_wait_seconds=kwargs["capacity_wait_seconds"],
            rotate_zones=bool(kwargs["fallback_zones"]),
            failover_on_quota=parse_env_bool(environ, "RUNPLZ_GCP_FAILOVER_ON_QUOTA", default=False),
        )
    baked = baked_environment_from_env("gcp", environ)
    if baked is not None:
        kwargs.update(baked_environment=baked, use_docker=False)
    raw_iap = environ.get("RUNPLZ_GCP_IAP_TUNNEL", "").strip()
    if raw_iap:
        kwargs["iap_tunnel"] = parse_env_bool(environ, "RUNPLZ_GCP_IAP_TUNNEL")
    return gcp_cls(**kwargs)


def aws_config_from_env(environ: Mapping[str, str] = os.environ) -> Any:
    """Build ``runplz.AwsConfig`` when AWS environment settings are provided.

    Returns ``None`` when neither ``RUNPLZ_AWS_REGION`` nor
    ``RUNPLZ_AWS_KEY_NAME`` is set.

    Parameters
    ----------
    environ : mapping of str to str, optional
        Environment mapping.

    Returns
    -------
    runplz.AwsConfig or None
    """
    region = environ.get("RUNPLZ_AWS_REGION", "").strip()
    key_name = environ.get("RUNPLZ_AWS_KEY_NAME", "").strip()
    if not region and not key_name:
        return None
    if not region or not key_name:
        raise ValueError(
            "Both RUNPLZ_AWS_REGION and RUNPLZ_AWS_KEY_NAME are required for "
            "AWS EC2 execution."
        )
    runplz = import_runplz()
    aws_cls = resolve_runplz_config_class(runplz, "AwsConfig")
    baked = baked_environment_from_env("aws", environ)
    return aws_cls(
        baked_environment=baked,
        use_docker=baked is None,
        region=region,
        key_name=key_name,
        ssh_user=environ.get("RUNPLZ_AWS_SSH_USER", "ubuntu").strip() or "ubuntu",
        ssh_key_path=environ.get("RUNPLZ_AWS_SSH_KEY_PATH", "").strip() or None,
        instance_type=environ.get("RUNPLZ_AWS_INSTANCE_TYPE", "").strip() or None,
        ami=environ.get("RUNPLZ_AWS_AMI", "").strip() or None,
        subnet_id=environ.get("RUNPLZ_AWS_SUBNET_ID", "").strip() or None,
        security_group_id=environ.get("RUNPLZ_AWS_SECURITY_GROUP_ID", "").strip() or None,
        iam_instance_profile=(
            environ.get("RUNPLZ_AWS_IAM_INSTANCE_PROFILE", "").strip() or None
        ),
        volume_gb=parse_env_int(environ, "RUNPLZ_AWS_VOLUME_GB"),
        spot=parse_env_bool(environ, "RUNPLZ_AWS_SPOT", default=False),
        on_finish=environ.get("RUNPLZ_AWS_ON_FINISH", "delete").strip() or "delete",
        max_runtime_seconds=parse_env_int(
            environ, "RUNPLZ_AWS_MAX_RUNTIME_SECONDS"
        ),
        ssh_ready_wait_seconds=parse_env_int(
            environ, "RUNPLZ_AWS_SSH_READY_WAIT_SECONDS", default=1800
        ),
        dry_run=parse_env_bool(environ, "RUNPLZ_AWS_DRY_RUN", default=False),
    )


def slurm_config_from_env(environ: Mapping[str, str] = os.environ) -> Any:
    """Build ``runplz.SlurmConfig`` from ``RUNPLZ_SLURM_*`` environment vars.

    Parameters
    ----------
    environ : mapping of str to str, optional
        Environment mapping.

    Returns
    -------
    runplz.SlurmConfig
    """
    runplz = import_runplz()
    slurm_cls = resolve_runplz_config_class(runplz, "SlurmConfig")
    return slurm_cls(
        baked_environment=baked_environment_from_env("slurm", environ),
        host=environ.get("RUNPLZ_SLURM_HOST", "").strip() or None,
        partition=environ.get("RUNPLZ_SLURM_PARTITION", "").strip() or None,
        gpu_partition=environ.get("RUNPLZ_SLURM_GPU_PARTITION", "").strip() or None,
        account=environ.get("RUNPLZ_SLURM_ACCOUNT", "").strip() or None,
        qos=environ.get("RUNPLZ_SLURM_QOS", "").strip() or None,
        gpu_qos=environ.get("RUNPLZ_SLURM_GPU_QOS", "").strip() or None,
        gres=environ.get("RUNPLZ_SLURM_GRES", "").strip() or None,
        runtime=environ.get("RUNPLZ_SLURM_RUNTIME", "apptainer").strip() or "apptainer",
        image_uri=environ.get("RUNPLZ_SLURM_IMAGE_URI", "").strip() or None,
        sif_cache_dir=environ.get("RUNPLZ_SLURM_SIF_CACHE_DIR", "").strip() or None,
        work_dir=environ.get("RUNPLZ_SLURM_WORK_DIR", "").strip() or None,
        bind_paths=parse_env_csv(environ, "RUNPLZ_SLURM_BIND_PATHS"),
        extra_sbatch_args=parse_env_csv(environ, "RUNPLZ_SLURM_EXTRA_SBATCH_ARGS"),
        ssh_key_path=environ.get("RUNPLZ_SLURM_SSH_KEY_PATH", "").strip() or None,
        port=parse_env_int(environ, "RUNPLZ_SLURM_PORT"),
        detach=parse_env_bool(environ, "RUNPLZ_SLURM_DETACH", default=False),
        dry_run=parse_env_bool(environ, "RUNPLZ_SLURM_DRY_RUN", default=False),
    )


def modal_config_from_env(
    environ: Mapping[str, str] = os.environ,
    *,
    detach: bool | None = None,
) -> Any:
    """Build ``runplz.ModalConfig`` from ``RUNPLZ_MODAL_*`` environment vars.

    Parameters
    ----------
    environ : mapping of str to str, optional
        Environment mapping.
    detach : bool, optional
        Explicit detach override. When ``None``, reads ``RUNPLZ_MODAL_DETACH``.

    Returns
    -------
    runplz.ModalConfig
    """
    runplz = import_runplz()
    modal_cls = resolve_runplz_config_class(runplz, "ModalConfig")
    effective_detach = (
        detach
        if detach is not None
        else parse_env_bool(environ, "RUNPLZ_MODAL_DETACH", default=False)
    )
    exclude = parse_env_csv(environ, "RUNPLZ_MODAL_EXCLUDE")
    if exclude:
        return modal_cls(detach=effective_detach, exclude=exclude)
    return modal_cls(detach=effective_detach)


def experiment_archive_from_env(
    environ: Mapping[str, str] = os.environ,
) -> Any:
    """Build ``runplz.experiments.ExperimentArchive`` when configured via env.

    Requires ``RUNPLZ_EXPERIMENT_ARCHIVE_BUCKET`` and a repo-relative
    ``RUNPLZ_EXPERIMENT_ARCHIVE_DIR``. Returns ``None`` when no archive bucket
    is configured.

    Parameters
    ----------
    environ : mapping of str to str, optional
        Environment mapping.

    Returns
    -------
    runplz.experiments.ExperimentArchive or None
    """
    bucket = environ.get("RUNPLZ_EXPERIMENT_ARCHIVE_BUCKET", "").strip()
    if not bucket:
        return None
    directory = environ.get("RUNPLZ_EXPERIMENT_ARCHIVE_DIR", "").strip()
    if not directory:
        raise ValueError(
            "RUNPLZ_EXPERIMENT_ARCHIVE_DIR (relative to repository root) is "
            "required when RUNPLZ_EXPERIMENT_ARCHIVE_BUCKET is set."
        )
    experiments_mod = importlib.import_module("runplz.experiments")
    name = environ.get("RUNPLZ_EXPERIMENT_ARCHIVE_NAME", "").strip() or None
    region = environ.get("RUNPLZ_EXPERIMENT_ARCHIVE_REGION", "").strip() or None
    return experiments_mod.ExperimentArchive(
        bucket=bucket,
        directory=directory,
        name=name,
        region=region,
    )


def build_cloud_app(
    name: str,
    *,
    environ: Mapping[str, str] = os.environ,
    repo_root: str | Path | None = None,
    modal_detach: bool | None = None,
    include_all_backends: bool = True,
) -> Any:
    """Build a ``runplz.App`` wired with MHCflurry's backend configurations.

    Parameters
    ----------
    name : str
        ``runplz`` application name.
    environ : mapping of str to str, optional
        Environment mapping supplying ``RUNPLZ_*`` config values.
    repo_root : str or Path, optional
        Explicit repository root (required for clean ``git archive``
        extractions that have no ``.git`` directory).
    modal_detach : bool, optional
        Explicit detach setting for ``ModalConfig``.
    include_all_backends : bool, optional
        When True (default), attaches ``brev_config``, ``modal_config``,
        ``slurm_config``, plus ``gcp_config``, ``aws_config``, and
        ``experiment_archive`` whenever their env vars are configured.

    Returns
    -------
    runplz.App
    """
    runplz = import_runplz()
    kwargs: dict[str, Any] = {
        "modal_config": modal_config_from_env(environ, detach=modal_detach),
    }
    if include_all_backends:
        kwargs["brev_config"] = brev_config_from_env(environ)
        try:
            resolve_runplz_config_class(runplz, "SlurmConfig")
        except (ImportError, AttributeError):
            pass
        else:
            kwargs["slurm_config"] = slurm_config_from_env(environ)
        gcp_cfg = gcp_config_from_env(environ)
        if gcp_cfg is not None:
            kwargs["gcp_config"] = gcp_cfg
        aws_cfg = aws_config_from_env(environ)
        if aws_cfg is not None:
            kwargs["aws_config"] = aws_cfg
        archive = experiment_archive_from_env(environ)
        if archive is not None:
            kwargs["experiment_archive"] = archive

    app = runplz.App(name, **kwargs)
    if repo_root is not None:
        resolved = Path(repo_root).resolve()
        if not (resolved / "pyproject.toml").is_file():
            raise ValueError(
                "Launch from a complete mhcflurry source checkout or archive "
                "(missing pyproject.toml under %s)" % resolved
            )
        app.repo_root = resolved
    return app


def detect_available_backends(
    *,
    verify_network: bool = False,
) -> dict[str, Any]:
    """Report supported training backends and their local readiness.

    Uses ``runplz.detect_backends(verify_network=verify_network)`` when
    ``runplz`` is installed; degrades cleanly when ``runplz`` is absent so
    operators immediately see how to install it.

    Parameters
    ----------
    verify_network : bool, optional
        When True, passes ``verify_network=True`` to
        ``runplz.detect_backends()`` to run bounded live credential/tool
        probes without launching compute.

    Returns
    -------
    dict
        JSON-serializable summary containing ``runplz_installed``,
        ``runplz_version``, ``runplz_compatible``, and per-backend status.
    """
    runplz_version: str | None = None
    runplz_compatible = False
    runplz_error: str | None = None
    detected: dict[str, Any] = {}
    try:
        runplz = import_runplz()
        runplz_version = getattr(runplz, "__version__", None)
        if runplz_version is not None:
            try:
                validate_runplz_version(runplz_version)
                runplz_compatible = True
            except ValueError as exc:
                runplz_error = str(exc)
        detect_fn = getattr(runplz, "detect_backends", None)
        if callable(detect_fn):
            raw_detected = detect_fn(verify_network=verify_network)
            for key, status in raw_detected.items():
                detected[str(key)] = {
                    "available": bool(getattr(status, "available", False)),
                    "reason": str(getattr(status, "reason", "")),
                    "source": str(getattr(status, "source", "")),
                }
    except ImportError as exc:
        runplz_error = str(exc)

    backends: list[dict[str, Any]] = []
    for spec in BACKEND_SPECS:
        if spec.runplz_backend is None:
            ready = True
            status_note = "ready (direct host/SSH execution)"
        elif runplz_version is None:
            ready = False
            status_note = "install mhcflurry[cloud] (%s)" % RUNPLZ_VERSION_SPEC
        elif spec.runplz_backend in detected:
            probe = detected[spec.runplz_backend]
            ready = probe["available"] and runplz_compatible
            status_note = probe["reason"] or (
                "ready" if probe["available"] else "unavailable"
            )
            if probe["available"] and not runplz_compatible and runplz_error:
                status_note = "upgrade required: %s" % runplz_error
        else:
            ready = False
            status_note = "backend not reported by installed runplz"

        backends.append({
            "name": spec.name,
            "lifecycle": spec.lifecycle,
            "runplz_backend": spec.runplz_backend,
            "requires_provision_opt_in": spec.requires_provision_opt_in,
            "supports_detach": spec.supports_detach,
            "default_on_finish": spec.default_on_finish,
            "ready": ready,
            "status": status_note,
            "summary": spec.summary,
            "auth_requirements": spec.auth_requirements,
        })

    return {
        "runplz_installed": runplz_version is not None,
        "runplz_version": runplz_version,
        "runplz_required": RUNPLZ_VERSION_SPEC,
        "runplz_compatible": runplz_compatible,
        "runplz_error": runplz_error,
        "backends": backends,
    }


def format_backend_table(report: Mapping[str, Any]) -> str:
    """Format the result of :func:`detect_available_backends` for terminal output.

    Parameters
    ----------
    report : mapping
        Output of :func:`detect_available_backends`.

    Returns
    -------
    str
    """
    lines: list[str] = []
    if report.get("runplz_installed"):
        compat = "compatible" if report.get("runplz_compatible") else "upgrade needed"
        lines.append(
            "runplz: %s (%s; requires %s)"
            % (report.get("runplz_version"), compat, report.get("runplz_required"))
        )
    else:
        lines.append(
            "runplz: not installed (install with `pip install 'mhcflurry[cloud]'` "
            "for %s)" % report.get("runplz_required")
        )
    if report.get("runplz_error"):
        lines.append("Note:   %s" % report["runplz_error"])
    lines.append("")

    groups = (
        ("Existing machines (no cloud provisioning)", "existing"),
        ("Provisioned cloud backends (require --confirm-provision on live runs)", "provisioned"),
        ("HPC batch scheduler", "scheduler"),
    )
    entries = list(report.get("backends", ()))
    for heading, lifecycle in groups:
        group_entries = [b for b in entries if b["lifecycle"] == lifecycle]
        if not group_entries:
            continue
        lines.append(heading + ":")
        for item in group_entries:
            state = "ready" if item["ready"] else "not ready"
            detach = "detach" if item["supports_detach"] else "attached"
            finish = (
                "on-finish=%s" % item["default_on_finish"]
                if item["default_on_finish"]
                else "managed"
            )
            lines.append(
                "  %-15s  %-9s  (%s, %s)  %s"
                % (item["name"], state, detach, finish, item["summary"])
            )
            lines.append("    status: %s" % item["status"])
            lines.append("    auth:   %s" % item["auth_requirements"])
        lines.append("")

    lines.append(
        "Use `scripts/release/retrain_evaluate_deploy.sh --help` for full "
        "workflow options or `runplz plan <backend> "
        "scripts/training/launch_pan_allele_training_remote.py --json` to "
        "preview placement offline."
    )
    return "\n".join(lines)
