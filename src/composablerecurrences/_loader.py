"""Shared library discovery, download, and ABI v2 ctypes bindings."""

from __future__ import annotations

import ctypes
import hashlib
import inspect
import os
import platform
import shutil
import sys
import tarfile
import tempfile
import threading
import urllib.request
import zipfile
from pathlib import Path
from typing import Final

import composablerecurrences._smc as _smc

CR_ABI_VERSION: Final[int] = 2
CR_CLIB_TAG: Final[str] = "clib-v0.2.0"

CR_OK: Final[int] = 0
CR_ERR_NULL_PTR: Final[int] = 1
CR_ERR_INVALID_DIM: Final[int] = 2
CR_ERR_INVALID_ARG: Final[int] = 3
CR_ERR_RUNTIME: Final[int] = 4

CR_PARAM_SCALAR: Final[int] = 0
CR_PARAM_PER_STRATUM: Final[int] = 1
CR_PARAM_TIME_VARYING: Final[int] = 2
CR_PARAM_STRATA_TIME: Final[int] = 3
CR_PARAM_PARTICLE_SCALAR: Final[int] = 4
CR_PARAM_PARTICLE_STRATA: Final[int] = 5
CR_PARAM_PARTICLE_STRATA_TIME: Final[int] = 6

CR_KERNEL_FIXED: Final[int] = 0
CR_KERNEL_TIME_SECONDARY: Final[int] = 1
CR_KERNEL_TIME_PRIMARY: Final[int] = 2

CR_COUPLING_IDENTITY: Final[int] = 0
CR_COUPLING_DIAGONAL: Final[int] = 1
CR_COUPLING_DENSE: Final[int] = 2
CR_COUPLING_DENSE_TIME: Final[int] = 3
CR_COUPLING_CSC: Final[int] = 4

CR_FORM_NONE: Final[int] = 0
CR_FORM_HAZARD: Final[int] = 1
CR_FORM_FLOOR: Final[int] = 2
CR_FORM_TRUNCATE: Final[int] = 3
CR_FORM_SHARE: Final[int] = 4

CR_MOD_DEPLETION: Final[int] = 0
CR_MOD_REDISTRIBUTE: Final[int] = 1
CR_MOD_ALLOCATE: Final[int] = 2
CR_MOD_SCALE_CLAMP: Final[int] = 3
CR_MOD_RECENT_EXP: Final[int] = 4

CR_PROPOSAL_RW_COV: Final[int] = 0
CR_PROPOSAL_INDEPENDENT: Final[int] = 1
CR_PROPOSAL_RW_DIAG: Final[int] = 2

_RELEASE_ASSETS: Final[dict[str, tuple[str, str]]] = {
    "linux-x86_64": (
        "libcomposablerecurrences-linux-x86_64.tar.gz",
        "0c7c3ce6c1a7b6e945304670b80090b9580cb3f0482ea847bf8f9368778a3cde",
    ),
    "linux-aarch64": (
        "libcomposablerecurrences-linux-aarch64.tar.gz",
        "c123496d895d08b98aae260691a5ebd787303bb3b4255d224468352619fc3473",
    ),
    "macos-aarch64": (
        "libcomposablerecurrences-macos-aarch64.tar.gz",
        "c16d7780e0316a1c457073d74fc414d01dce312231c32f46cb953b19f4538c76",
    ),
    "windows-x86_64": (
        "libcomposablerecurrences-windows-x86_64.zip",
        "8894cdb535227cb3302a4b9adefd26f51b66c76d854befa12d89d35a06c2694f",
    ),
}

_API_SYMBOLS: Final[tuple[str, ...]] = (
    "cr_compose_delays",
    "cr_smc_run",
    "cr_smc2_run",
    "cr_recurrence_simple",
    "cr_recurrence_depletion",
    "cr_convolve",
    "cr_contributions",
    "cr_recurrence_step_particles",
)


class CrParam(ctypes.Structure):
    """C ``cr_param_t`` descriptor."""

    _fields_ = [
        ("kind", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
        ("value", ctypes.c_double),
        ("data", ctypes.POINTER(ctypes.c_double)),
    ]


class CrKernel(ctypes.Structure):
    """C ``cr_kernel_t`` descriptor."""

    _fields_ = [
        ("kind", ctypes.c_int32),
        ("n_lags", ctypes.c_int32),
        ("n_times", ctypes.c_int32),
        ("per_stratum", ctypes.c_int32),
        ("data", ctypes.POINTER(ctypes.c_double)),
    ]


class CrCoupling(ctypes.Structure):
    """C ``cr_coupling_t`` descriptor."""

    _fields_ = [
        ("kind", ctypes.c_int32),
        ("n_times", ctypes.c_int32),
        ("nnz", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
        ("data", ctypes.POINTER(ctypes.c_double)),
        ("colptr", ctypes.POINTER(ctypes.c_int32)),
        ("rowind", ctypes.POINTER(ctypes.c_int32)),
    ]


class CrFlow(ctypes.Structure):
    """C ``cr_flow_t`` descriptor."""

    _fields_ = [
        ("from_pool", ctypes.c_int32),
        ("to_pool", ctypes.c_int32),
        ("form", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
        ("kappa", ctypes.c_double),
        ("demand", CrParam),
    ]


class CrModifier(ctypes.Structure):
    """C ``cr_modifier_t`` descriptor."""

    _fields_ = [
        ("kind", ctypes.c_int32),
        ("n_pools", ctypes.c_int32),
        ("draw_form", ctypes.c_int32),
        ("into_pool", ctypes.c_int32),
        ("queue_overflow", ctypes.c_int32),
        ("n_flows", ctypes.c_int32),
        ("n_groups", ctypes.c_int32),
        ("is_kernel", ctypes.c_int32),
        ("form_param", ctypes.c_double),
        ("param1", CrParam),
        ("param2", CrParam),
        ("clamp_lo", ctypes.c_double),
        ("clamp_hi", ctypes.c_double),
        ("weights", ctypes.POINTER(ctypes.c_double)),
        ("init_pools", ctypes.POINTER(ctypes.c_double)),
        ("matrix", ctypes.POINTER(ctypes.c_double)),
        ("flows", ctypes.POINTER(CrFlow)),
        ("group_offsets", ctypes.POINTER(ctypes.c_int32)),
        ("group_strata", ctypes.POINTER(ctypes.c_int32)),
    ]


class CrSmcSpec(ctypes.Structure):
    """C ``cr_smc_spec_t`` descriptor."""

    _fields_ = [
        ("gi_kernel", ctypes.POINTER(CrKernel)),
        ("coupling", ctypes.POINTER(CrCoupling)),
        ("n_modifiers", ctypes.c_int32),
        ("state_len", ctypes.c_int32),
        ("modifiers", ctypes.POINTER(CrModifier)),
        ("n_strata", ctypes.c_int32),
        ("n_times", ctypes.c_int32),
        ("n_particles", ctypes.c_int32),
        ("n_pre_delay", ctypes.c_int32),
        ("n_delay", ctypes.c_int32),
        ("n_trunc", ctypes.c_int32),
        ("start_time", ctypes.c_int32),
        ("n_init_hist", ctypes.c_int32),
        ("n_delay_tail", ctypes.c_int32),
        ("obs_mode", ctypes.c_int32),
        ("ar_order", ctypes.c_int32),
        ("dow_len", ctypes.c_int32),
        ("start_dow", ctypes.c_int32),
        ("n_nowcast", ctypes.c_int32),
        ("seed", ctypes.c_uint64),
        ("sigma_global", ctypes.c_double),
        ("sigma_local", ctypes.c_double),
        ("phi", ctypes.POINTER(ctypes.c_double)),
        ("dispersion", ctypes.c_double),
        ("init_sd", ctypes.c_double),
        ("ess_thresh", ctypes.c_double),
        ("obs_cases", ctypes.POINTER(ctypes.c_double)),
        ("obs_tri", ctypes.POINTER(ctypes.c_double)),
        ("pre_delay_w", ctypes.POINTER(ctypes.c_double)),
        ("delay_w", ctypes.POINTER(ctypes.c_double)),
        ("trunc_w", ctypes.POINTER(ctypes.c_double)),
        ("dow_w", ctypes.POINTER(ctypes.c_double)),
        ("rho", ctypes.POINTER(ctypes.c_double)),
        ("imports", ctypes.POINTER(ctypes.c_double)),
        ("init_hist", ctypes.POINTER(ctypes.c_double)),
        ("init_state", ctypes.POINTER(ctypes.c_double)),
        ("init_lrt", ctypes.POINTER(ctypes.c_double)),
        ("init_dtail", ctypes.POINTER(ctypes.c_double)),
        ("mu_log_r", ctypes.POINTER(ctypes.c_double)),
    ]


class CrSmcOut(ctypes.Structure):
    """C ``cr_smc_out_t`` descriptor."""

    _fields_ = [
        ("log_lik", ctypes.c_double),
        ("keep_tail", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
        ("ess", ctypes.POINTER(ctypes.c_double)),
        ("rt_draws", ctypes.POINTER(ctypes.c_double)),
        ("inf_draws", ctypes.POINTER(ctypes.c_double)),
        ("rep_draws", ctypes.POINTER(ctypes.c_double)),
        ("nowcast_draws", ctypes.POINTER(ctypes.c_double)),
        ("final_state", ctypes.POINTER(ctypes.c_double)),
        ("final_log_rt", ctypes.POINTER(ctypes.c_double)),
        ("final_delay_tail", ctypes.POINTER(ctypes.c_double)),
    ]


class CrSmc2Spec(ctypes.Structure):
    """C ``cr_smc2_spec_t`` descriptor."""

    _fields_ = [
        ("base", CrSmcSpec),
        ("max_particles", ctypes.c_int32),
        ("n_param_particles", ctypes.c_int32),
        ("n_rejuvenate", ctypes.c_int32),
        ("proposal_mode", ctypes.c_int32),
        ("estimate_dow", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
        ("min_accept_rate", ctypes.c_double),
        ("proposal_scale", ctypes.c_double),
        ("dow_prior_sd", ctypes.c_double),
        ("prior_lower", ctypes.POINTER(ctypes.c_double)),
        ("prior_upper", ctypes.POINTER(ctypes.c_double)),
        ("proposal_sd", ctypes.POINTER(ctypes.c_double)),
        ("theta_init", ctypes.POINTER(ctypes.c_double)),
        ("dow_init", ctypes.POINTER(ctypes.c_double)),
    ]


class CrSmc2Out(ctypes.Structure):
    """C ``cr_smc2_out_t`` descriptor."""

    _fields_ = [
        ("pf", CrSmcOut),
        ("log_evidence", ctypes.c_double),
        ("outer_ess", ctypes.c_double),
        ("accept_rate", ctypes.c_double),
        ("final_n_particles", ctypes.c_int32),
        ("n_expansions", ctypes.c_int32),
        ("theta_draws", ctypes.POINTER(ctypes.c_double)),
        ("param_log_liks", ctypes.POINTER(ctypes.c_double)),
        ("dow_draws", ctypes.POINTER(ctypes.c_double)),
    ]


_LOADED_LIB: ctypes.CDLL | None = None
_LOADED_PATH: Path | None = None
_DLL_HANDLES: list[object] = []
_LIB_LOCK: Final[threading.Lock] = threading.Lock()


def _detect_target() -> str | None:
    sys_name = platform.system().lower()
    arch = platform.machine().lower()
    is_arm = arch in ("arm64", "aarch64")
    is_x64 = arch in ("x86_64", "x86-64", "amd64")
    if sys_name == "darwin" and is_arm:
        return "macos-aarch64"
    if sys_name == "linux" and is_x64:
        return "linux-x86_64"
    if sys_name == "linux" and is_arm:
        return "linux-aarch64"
    if sys_name == "windows" and is_x64:
        return "windows-x86_64"
    return None


def _lib_candidates(target: str | None) -> tuple[Path, ...]:
    if target == "windows-x86_64" or sys.platform == "win32":
        return (
            Path("bin") / "libcomposablerecurrences.dll",
            Path("lib") / "libcomposablerecurrences.dll",
        )
    if target == "macos-aarch64" or sys.platform == "darwin":
        return (Path("lib") / "libcomposablerecurrences.dylib",)
    return (Path("lib") / "libcomposablerecurrences.so",)


def _cache_dir() -> Path:
    custom = os.environ.get("COMPOSABLERECURRENCES_CACHE", "").strip()
    if custom:
        return Path(custom)
    if sys.platform == "win32":
        base = Path(
            os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")
        )
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    tag = os.environ.get("COMPOSABLERECURRENCES_CLIB_TAG", CR_CLIB_TAG)
    return base / "composablerecurrences" / tag


def _find_in_bundle(root: Path, target: str | None) -> Path | None:
    for rel in _lib_candidates(target):
        p = root / rel
        if p.is_file():
            return p
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_bundle(dest: Path, target: str) -> Path:
    asset, expected_sha = _RELEASE_ASSETS[target]
    tag = (
        os.environ.get("COMPOSABLERECURRENCES_CLIB_TAG", CR_CLIB_TAG).strip()
        or CR_CLIB_TAG
    )
    base_url = os.environ.get("COMPOSABLERECURRENCES_RELEASE_BASE", "").strip()
    if not base_url:
        base_url = (
            "https://github.com/seabbs/"
            f"composablerecurrences/releases/download/{tag}"
        )
    url = f"{base_url.rstrip('/')}/{asset}"
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        archive = tmp / asset
        with (
            urllib.request.urlopen(url, timeout=60) as resp,
            archive.open("wb") as fh,
        ):
            shutil.copyfileobj(resp, fh)
        has_base_override = bool(
            os.environ.get("COMPOSABLERECURRENCES_RELEASE_BASE", "").strip()
        )
        if expected_sha and not has_base_override and tag == CR_CLIB_TAG:
            actual = _sha256_file(archive)
            if actual != expected_sha:
                raise RuntimeError(
                    f"SHA-256 mismatch for {asset}: "
                    f"expected {expected_sha}, got {actual}"
                )
        extract_dir = tmp / "extract"
        extract_dir.mkdir()
        if asset.endswith(".zip"):
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(extract_dir)
        else:
            with tarfile.open(archive, "r:gz") as tf:
                if "filter" in inspect.signature(tf.extractall).parameters:
                    tf.extractall(extract_dir, filter="data")
                else:
                    tf.extractall(extract_dir)
        root = extract_dir
        children = list(extract_dir.iterdir())
        if len(children) == 1 and children[0].is_dir():
            sub = children[0]
            if _find_in_bundle(sub, target) is not None:
                root = sub
        for item in root.iterdir():
            dst_item = dest / item.name
            if dst_item.exists():
                if dst_item.is_dir():
                    shutil.rmtree(dst_item)
                else:
                    dst_item.unlink()
            shutil.move(str(item), str(dst_item))
    found = _find_in_bundle(dest, target)
    if found is None:
        raise RuntimeError(
            f"Extracted {asset} into {dest} without shared library"
        )
    return found


def resolve_lib_path(*, download: bool = True) -> Path:
    """Resolve the path to ``libcomposablerecurrences``.

    When ``download=False``, raises ``FileNotFoundError`` if no local or cached
    library exists instead of downloading a release bundle.
    """
    env_lib = os.environ.get("COMPOSABLERECURRENCES_LIB", "").strip()
    if env_lib:
        p = Path(env_lib).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(
                f"COMPOSABLERECURRENCES_LIB does not exist: {p}"
            )
        return p
    target = _detect_target()
    env_bundle = os.environ.get("COMPOSABLERECURRENCES_BUNDLE", "").strip()
    if env_bundle:
        found = _find_in_bundle(Path(env_bundle), target)
        if found is not None:
            return found.resolve()
    cached = _cache_dir()
    found = _find_in_bundle(cached, target)
    if found is not None:
        return found.resolve()
    if not download:
        raise FileNotFoundError(
            "libcomposablerecurrences not found locally and download=False"
        )
    if os.environ.get("COMPOSABLERECURRENCES_OFFLINE", "").lower() == "true":
        raise RuntimeError(
            "libcomposablerecurrences not found locally and offline mode set"
        )
    if target is None or target not in _RELEASE_ASSETS:
        raise RuntimeError(
            f"No prebuilt libcomposablerecurrences release for "
            f"{platform.system()} / {platform.machine()}. Set "
            "COMPOSABLERECURRENCES_LIB to a compiled shared library."
        )
    return _download_bundle(cached, target).resolve()


def _bind_prototypes(lib: ctypes.CDLL) -> None:
    lib.cr_abi_version.argtypes = []
    lib.cr_abi_version.restype = ctypes.c_int32

    lib.cr_recurrence_sizes.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(CrKernel),
        ctypes.c_int32,
        ctypes.POINTER(CrModifier),
        ctypes.c_int32,
    ]
    lib.cr_recurrence_sizes.restype = ctypes.c_int32

    lib.cr_recurrence_run.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(CrKernel),
        ctypes.POINTER(CrCoupling),
        ctypes.c_int32,
        ctypes.POINTER(CrModifier),
        ctypes.POINTER(CrParam),
        ctypes.POINTER(CrParam),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.cr_recurrence_run.restype = ctypes.c_int32

    lib.cr_recurrence_step_particles.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(CrKernel),
        ctypes.POINTER(CrCoupling),
        ctypes.c_int32,
        ctypes.POINTER(CrModifier),
        ctypes.POINTER(CrParam),
        ctypes.POINTER(CrParam),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.cr_recurrence_step_particles.restype = ctypes.c_int32

    lib.cr_recurrence_simple.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.cr_recurrence_simple.restype = ctypes.c_int32

    lib.cr_recurrence_depletion.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.cr_recurrence_depletion.restype = ctypes.c_int32

    lib.cr_convolve.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(CrKernel),
        ctypes.POINTER(CrParam),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.cr_convolve.restype = ctypes.c_int32

    lib.cr_contributions.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(CrKernel),
        ctypes.POINTER(CrParam),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.cr_contributions.restype = ctypes.c_int32

    lib.cr_table_contributions.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.cr_table_contributions.restype = ctypes.c_int32

    lib.cr_window_sums.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.cr_window_sums.restype = ctypes.c_int32

    lib.cr_growth.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.cr_growth.restype = ctypes.c_int32

    lib.cr_compose_delays.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.cr_compose_delays.restype = ctypes.c_int32

    lib.cr_smc_run.argtypes = [
        ctypes.POINTER(CrSmcSpec),
        ctypes.POINTER(CrSmcOut),
    ]
    lib.cr_smc_run.restype = ctypes.c_int32

    lib.cr_smc2_run.argtypes = [
        ctypes.POINTER(CrSmc2Spec),
        ctypes.POINTER(CrSmc2Out),
    ]
    lib.cr_smc2_run.restype = ctypes.c_int32


def _load_windows(path: Path) -> ctypes.CDLL:
    lib_dir = path.parent
    add_dll_dir = getattr(os, "add_dll_directory", None)
    if add_dll_dir is not None:
        _DLL_HANDLES.append(add_dll_dir(str(lib_dir)))
    preload = (
        "libwinpthread-1.dll",
        "libgcc_s_seh-1.dll",
        "libquadmath-0.dll",
        "libgfortran-5.dll",
        "libstdc++-6.dll",
        "libopenlibm.dll",
        "libpcre2-8.dll",
        "libopenblas64_.dll",
    )
    had_path = "PATH" in os.environ
    old_path = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{lib_dir};{old_path}" if old_path else str(lib_dir)
    try:
        for dll in preload:
            candidate = lib_dir / dll
            if candidate.is_file():
                _DLL_HANDLES.append(ctypes.CDLL(str(candidate)))
        lib = ctypes.CDLL(str(path))
        _bind_prototypes(lib)
        abi = int(lib.cr_abi_version())
    finally:
        if had_path:
            os.environ["PATH"] = old_path
        else:
            os.environ.pop("PATH", None)
    if abi != CR_ABI_VERSION:
        raise RuntimeError(
            f"ABI mismatch for {path}: expected {CR_ABI_VERSION}, got {abi}"
        )
    return lib


def get_lib() -> ctypes.CDLL:
    """Load ``libcomposablerecurrences``, verify ABI v2, and bind ``_smc``."""
    global _LOADED_LIB, _LOADED_PATH
    if _LOADED_LIB is not None:
        return _LOADED_LIB
    with _LIB_LOCK:
        if _LOADED_LIB is not None:
            return _LOADED_LIB
        path = resolve_lib_path()
        if sys.platform == "win32":
            lib = _load_windows(path)
        else:
            lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
            _bind_prototypes(lib)
            abi = int(lib.cr_abi_version())
            if abi != CR_ABI_VERSION:
                raise RuntimeError(
                    f"ABI mismatch for {path}: expected {CR_ABI_VERSION}, "
                    f"got {abi}"
                )
        ptrs = {
            sym: int(ctypes.cast(getattr(lib, sym), ctypes.c_void_p).value or 0)
            for sym in _API_SYMBOLS
        }
        _smc.init_api(ptrs)
        _LOADED_LIB = lib
        _LOADED_PATH = path
        return lib


def check_status(status: int, where: str) -> None:
    """Raise ``RuntimeError`` when a C API status code is non-zero."""
    if status == CR_OK:
        return
    reasons = {
        CR_ERR_NULL_PTR: "unexpected null pointer (CR_ERR_NULL_PTR)",
        CR_ERR_INVALID_DIM: (
            "invalid dimension or time range (CR_ERR_INVALID_DIM)"
        ),
        CR_ERR_INVALID_ARG: "invalid argument or option (CR_ERR_INVALID_ARG)",
        CR_ERR_RUNTIME: "runtime evaluation failure (CR_ERR_RUNTIME)",
    }
    reason = reasons.get(status, f"unknown status (code {status})")
    raise RuntimeError(f"{where} failed: {reason}")


def abi_version() -> int:
    """Return the loaded libcomposablerecurrences C ABI version."""
    return int(get_lib().cr_abi_version())


def has_lib() -> bool:
    """Return True if libcomposablerecurrences can be resolved and loaded."""
    try:
        get_lib()
        return True
    except Exception:
        return False


def lib_path() -> str | None:
    """Return local path to libcomposablerecurrences without downloading."""
    if _LOADED_PATH is not None:
        return str(_LOADED_PATH)
    try:
        return str(resolve_lib_path(download=False))
    except Exception:
        return None
