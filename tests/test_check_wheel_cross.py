"""Unit tests for static cross-compiled wheel verification in .github/scripts/check_wheel.py."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import struct
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github" / "scripts" / "check_wheel.py"


def _load_check_wheel():
    spec = importlib.util.spec_from_file_location("check_wheel_mod", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_macho_bytes(cputype: int) -> bytes:
    # Minimal 64-bit little-endian Mach-O header (magic + cputype + padding)
    return struct.pack("<II", 0xFEEDFACF, cputype) + b"\x00" * 24


def _build_synthetic_wheel(
    dest_dir: Path,
    *,
    version: str = "4.1.0",
    platform: str = "macosx_11_0_arm64",
    meta_version: str | None = None,
    cputype: int = 0x0100000C,
    extra_entries: dict[str, bytes] | None = None,
    corrupt_record: bool = False,
) -> Path:
    whl = dest_dir / f"zero_ring_sim-{version}-cp310-abi3-{platform}.whl"
    dist_info = f"zero_ring_sim-{version}.dist-info"
    files: dict[str, bytes] = {}

    for py_file in (ROOT / "src" / "zero_ring_sim").rglob("*.py"):
        rel = py_file.relative_to(ROOT / "src").as_posix()
        files[rel] = py_file.read_bytes()

    files["zero_ring_sim/_rust_core.abi3.so"] = _make_macho_bytes(cputype)
    files[f"{dist_info}/METADATA"] = (
        f"Metadata-Version: 2.3\nName: zero-ring-sim\nVersion: {meta_version or version}\n"
    ).encode("utf-8")
    files[f"{dist_info}/WHEEL"] = (
        f"Wheel-Version: 1.0\nGenerator: maturin\nRoot-Is-Purelib: false\nTag: cp310-abi3-{platform}\n"
    ).encode("utf-8")

    if extra_entries:
        files.update(extra_entries)

    record_lines: list[str] = []
    for member, raw in sorted(files.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")
        if corrupt_record and member.endswith("_rust_core.abi3.so"):
            digest = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        record_lines.append(f"{member},sha256={digest},{len(raw)}")
    record_name = f"{dist_info}/RECORD"
    record_lines.append(f"{record_name},,")
    files[record_name] = ("\n".join(record_lines) + "\n").encode("utf-8")

    with ZipFile(whl, "w") as zf:
        for member, raw in files.items():
            zf.writestr(member, raw)
    return whl


def test_cross_wheel_check_passes_valid_arm64_wheel(tmp_path, monkeypatch):
    mod = _load_check_wheel()
    monkeypatch.setenv("RELEASE_VERSION", "4.1.0")
    _build_synthetic_wheel(tmp_path)
    mod.check(tmp_path, cross_arch="arm64")


def test_cross_wheel_check_rejects_wrong_cpu_arch(tmp_path, monkeypatch):
    mod = _load_check_wheel()
    monkeypatch.setenv("RELEASE_VERSION", "4.1.0")
    # 0x01000007 is CPU_TYPE_X86_64 inside an arm64-tagged wheel
    _build_synthetic_wheel(tmp_path, cputype=0x01000007)
    with pytest.raises(ValueError, match="Mach-O architecture mismatch"):
        mod.check(tmp_path, cross_arch="arm64")


def test_cross_wheel_check_rejects_pycache_metadata_mismatch_and_bad_record(tmp_path, monkeypatch):
    mod = _load_check_wheel()
    monkeypatch.setenv("RELEASE_VERSION", "4.1.0")

    d1 = tmp_path / "cache"
    d1.mkdir()
    _build_synthetic_wheel(d1, extra_entries={"zero_ring_sim/__pycache__/cli.cpython-312.pyc": b"1234"})
    with pytest.raises(ValueError, match="cache/bytecode"):
        mod.check(d1, cross_arch="arm64")

    d2 = tmp_path / "ver"
    d2.mkdir()
    _build_synthetic_wheel(d2, meta_version="4.0.1")
    with pytest.raises(ValueError, match="METADATA Version"):
        mod.check(d2, cross_arch="arm64")

    d3 = tmp_path / "rec"
    d3.mkdir()
    _build_synthetic_wheel(d3, corrupt_record=True)
    with pytest.raises(ValueError, match="RECORD sha256 mismatch"):
        mod.check(d3, cross_arch="arm64")

    d4 = tmp_path / "leak"
    d4.mkdir()
    _build_synthetic_wheel(
        d4,
        extra_entries={"zero_ring_sim-4.1.0.dist-info/direct_url.json": b'{"url":"file:///Users/runner/work/repo"}'},
    )
    with pytest.raises(ValueError, match="Local path leak"):
        mod.check(d4, cross_arch="arm64")
