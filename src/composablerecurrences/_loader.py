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
import urllib.request
import zipfile
from pathlib import Path
from typing import Final

CR_ABI_VERSION: Final[int] = 1
CR_CLIB_TAG: Final[str] = "clib-v0.1.0"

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

_RELEASE_ASSETS: Final[dict[str, tuple[str, str]]] = {
    "linux-x86_64": (
        "libcomposablerecurrences-linux-x86_64.tar.gz",
        "bb786fb41a0a1d76474d194d771663f00e479d4bda40878deaea54fba2e4e6a5",
    ),
    "linux-aarch64": (
        "libcomposablerecurrences-linux-aarch64.tar.gz",
        "4fde85c92ec29b48a8d36fcc7a65b5b9ee315ec11a197cd25ec398d27e61c69d",
    ),
    "macos-aarch64": (
        "libcomposablerecurrences-macos-aarch64.tar.gz",
        "ee906828ea6be5d332243a9d00b2186833cd46753e4267a0c5db55a80af17474",
    ),
    "windows-x86_64": (
        "libcomposablerecurrences-windows-x86_64.zip",
        "bcbb5f7f42b2dd499b33a7c0364f8c3f2f6a6d06771d2c169819003387361836",
    ),
}


class CrParam(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
        ("value", ctypes.c_double),
        ("data", ctypes.POINTER(ctypes.c_double)),
    ]


class CrKernel(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("n_lags", ctypes.c_int32),
        ("n_times", ctypes.c_int32),
        ("per_stratum", ctypes.c_int32),
        ("data", ctypes.POINTER(ctypes.c_double)),
    ]


class CrCoupling(ctypes.Structure):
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
    _fields_ = [
        ("from_pool", ctypes.c_int32),
        ("to_pool", ctypes.c_int32),
        ("form", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
        ("kappa", ctypes.c_double),
        ("demand", CrParam),
    ]


class CrModifier(ctypes.Structure):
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


_LOADED_LIB: ctypes.CDLL | None = None
_LOADED_PATH: Path | None = None
_DLL_HANDLES: list[object] = []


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
    tag = os.environ.get("COMPOSABLERECURRENCES_CLIB_TAG", CR_CLIB_TAG)
    base_url = os.environ.get("COMPOSABLERECURRENCES_RELEASE_BASE", "").strip()
    if not base_url:
        base_url = (
            "https://github.com/seabbs-bot/"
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
        if not os.environ.get("COMPOSABLERECURRENCES_RELEASE_BASE", "").strip():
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
        children = [c for c in extract_dir.iterdir()]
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


def resolve_lib_path() -> Path:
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
    old_path = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{lib_dir};{old_path}"
    try:
        for dll in preload:
            candidate = lib_dir / dll
            if candidate.is_file():
                _DLL_HANDLES.append(ctypes.CDLL(str(candidate)))
        lib = ctypes.CDLL(str(path))
        _bind_prototypes(lib)
        abi = int(lib.cr_abi_version())
    finally:
        os.environ["PATH"] = old_path
    if abi != CR_ABI_VERSION:
        raise RuntimeError(
            f"ABI mismatch for {path}: expected {CR_ABI_VERSION}, got {abi}"
        )
    return lib


def get_lib() -> ctypes.CDLL:
    global _LOADED_LIB, _LOADED_PATH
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
                f"ABI mismatch for {path}: expected {CR_ABI_VERSION}, got {abi}"
            )
    _LOADED_LIB = lib
    _LOADED_PATH = path
    return lib


def check_status(status: int, where: str) -> None:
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
    """Return the resolved path to libcomposablerecurrences, or None."""
    try:
        return str(resolve_lib_path())
    except Exception:
        return None
