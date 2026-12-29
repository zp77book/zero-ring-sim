"""Install one native wheel in isolation and run the repository's parity suite,
or verify a cross-compiled wheel's integrity and binary architecture statically.

Run with Python 3.12 from any directory:
    python .github/scripts/check_wheel.py dist
    python .github/scripts/check_wheel.py dist --cross-arch arm64
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import venv
import xml.etree.ElementTree as ET
from email.parser import Parser
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
TEST = ROOT / "tests" / "test_rust_python_parity.py"

# Mach-O magic numbers and CPU types for static binary architecture verification
MH_MAGIC_64 = 0xFEEDFACF
MH_CIGAM_64 = 0xCFFAEDFE
FAT_MAGIC = 0xCAFEBABE
FAT_CIGAM = 0xBEBAFECA
FAT_MAGIC_64 = 0xCAFEBABF
FAT_CIGAM_64 = 0xBFBAFECA
CPU_TYPE_X86_64 = 0x01000007
CPU_TYPE_ARM64 = 0x0100000C

MACH_CPU_NAMES = {
    CPU_TYPE_ARM64: "arm64",
    CPU_TYPE_X86_64: "x86_64",
}

LOCAL_PATH_LEAK_RE = re.compile(
    r"(?:file://|[A-Za-z]:\\|/Users/|/home/|/runner/work/|/private/var/)",
    re.IGNORECASE,
)

PROBE = """
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.metadata import version
from pathlib import Path
import zero_ring_sim as z
from zero_ring_sim import _backend, _rust_core

for module in (z, _rust_core):
    path = Path(module.__file__).resolve()
    print('Loaded', path)
    assert path.is_relative_to(Path(sys.prefix).resolve()), path
assert any(_rust_core.__file__.endswith(ext) for ext in EXTENSION_SUFFIXES)
assert z.HAS_RUST_CORE and _backend.use_rust('auto')
assert _backend.rust_core is _rust_core and not _backend.use_rust('python')
assert version('zero-ring-sim') == z.__version__ == _rust_core.__version__ == sys.argv[1]
"""


def _inspect_macho_archs(binary_path: Path) -> list[str]:
    """Parse Mach-O (thin 64-bit or fat) headers to return architecture names."""
    data = binary_path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"Binary {binary_path.name} is too small to be a valid Mach-O file")
    magic_be = struct.unpack(">I", data[:4])[0]
    magic_le = struct.unpack("<I", data[:4])[0]

    if magic_le == MH_MAGIC_64:
        cputype = struct.unpack("<I", data[4:8])[0]
        return [MACH_CPU_NAMES.get(cputype, f"unknown(0x{cputype:x})")]
    if magic_be == MH_MAGIC_64:
        cputype = struct.unpack(">I", data[4:8])[0]
        return [MACH_CPU_NAMES.get(cputype, f"unknown(0x{cputype:x})")]
    if magic_be in (FAT_MAGIC, FAT_MAGIC_64):
        nfat = struct.unpack(">I", data[4:8])[0]
        stride = 20 if magic_be == FAT_MAGIC else 32
        archs: list[str] = []
        for idx in range(nfat):
            offset = 8 + idx * stride
            if offset + 4 > len(data):
                raise ValueError(f"Truncated fat Mach-O header in {binary_path.name}")
            cputype = struct.unpack(">I", data[offset : offset + 4])[0]
            archs.append(MACH_CPU_NAMES.get(cputype, f"unknown(0x{cputype:x})"))
        return archs
    raise ValueError(
        f"Unrecognized Mach-O magic in {binary_path.name}: 0x{magic_be:08x} (BE) / 0x{magic_le:08x} (LE)"
    )


def _verify_binary_arch(binary_path: Path, expected_arch: str) -> None:
    """Verify compiled extension architecture strictly matches expected_arch."""
    macho_archs = _inspect_macho_archs(binary_path)
    if macho_archs != [expected_arch]:
        raise ValueError(
            f"Mach-O architecture mismatch for {binary_path.name}: "
            f"got {macho_archs}, expected {[expected_arch]}"
        )
    if sys.platform == "darwin" and shutil.which("lipo"):
        out = subprocess.check_output(["lipo", "-archs", str(binary_path)], text=True).strip()
        lipo_archs = out.split()
        if lipo_archs != [expected_arch]:
            raise ValueError(
                f"lipo -archs mismatch for {binary_path.name}: "
                f"got {lipo_archs}, expected {[expected_arch]}"
            )


def _verify_wheel_common(folder: Path, *, cross_arch: str | None = None) -> tuple[Path, str, str]:
    """Validate wheel filename, zip integrity, Python sources, and metadata hygiene."""
    wheels = list(folder.resolve().glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError(f"Expected exactly one native wheel, found {wheels}")
    wheel = wheels[0]
    parts = wheel.stem.split("-")
    if len(parts) != 5:
        raise ValueError(f"Unexpected wheel filename format: {wheel.name}")
    name, version, interpreter, abi, platform = parts
    if (name, interpreter, abi) != ("zero_ring_sim", "cp310", "abi3"):
        raise ValueError(f"Unexpected distribution or ABI: {wheel.name}")
    expected = os.environ.get("RELEASE_VERSION")
    if expected and version != expected:
        raise ValueError(f"Wheel version {version} does not match {expected}")
    if cross_arch is None and sys.platform == "linux" and "manylinux" not in platform:
        raise ValueError(f"Linux wheel lacks a manylinux tag: {platform}")
    if cross_arch is not None:
        if cross_arch not in platform:
            raise ValueError(f"Cross-compiled wheel platform tag {platform!r} does not contain {cross_arch!r}")
        if cross_arch == "arm64" and "x86_64" in platform:
            raise ValueError(f"Cross-compiled arm64 wheel unexpectedly tagged as x86_64: {platform!r}")

    with ZipFile(wheel) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"Corrupted wheel archive member: {bad_member}")

        names = archive.namelist()
        name_set = set(names)
        missing = {
            p.relative_to(ROOT / "src").as_posix()
            for p in (ROOT / "src/zero_ring_sim").rglob("*.py")
        } - name_set
        if missing:
            raise ValueError(f"Missing Python modules: {sorted(missing)}")

        if cross_arch is not None:
            # Verify zero bytecode/cache artifacts
            bad_cache = [
                n for n in names
                if "__pycache__" in n.split("/") or n.endswith((".pyc", ".pyo"))
            ]
            if bad_cache:
                raise ValueError(f"Wheel contains disallowed cache/bytecode files: {bad_cache}")

            dist_info = f"{name}-{version}.dist-info"
            meta_name = f"{dist_info}/METADATA"
            record_name = f"{dist_info}/RECORD"
            if meta_name not in name_set:
                raise ValueError(f"Missing {meta_name} in {wheel.name}")
            if record_name not in name_set:
                raise ValueError(f"Missing {record_name} in {wheel.name}")

            meta_text = archive.read(meta_name).decode("utf-8")
            meta = Parser().parsestr(meta_text)
            if meta.get("Name") != "zero-ring-sim":
                raise ValueError(f"Unexpected METADATA Name: {meta.get('Name')!r}")
            if meta.get("Version") != version:
                raise ValueError(
                    f"METADATA Version {meta.get('Version')!r} does not match wheel version {version!r}"
                )

            # Check dist-info metadata headers & files for local host path leaks
            # (for METADATA, inspect header block only so README prose examples do not false-positive)
            for member in names:
                if member.startswith(f"{dist_info}/"):
                    text = archive.read(member).decode("utf-8", errors="replace")
                    if member == meta_name:
                        text = text.split("\n\n", 1)[0].split("\r\n\r\n", 1)[0]
                    leak = LOCAL_PATH_LEAK_RE.search(text)
                    if leak:
                        raise ValueError(
                            f"Local path leak ({leak.group(0)!r}) detected in {member}"
                        )

            # Validate RECORD entries & SHA-256 digests
            record_text = archive.read(record_name).decode("utf-8")
            rows = list(csv.reader(record_text.splitlines()))
            if not rows:
                raise ValueError(f"Empty RECORD file in {wheel.name}")
            recorded: dict[str, tuple[str, str]] = {}
            for row in rows:
                if len(row) != 3:
                    raise ValueError(f"Malformed RECORD row in {wheel.name}: {row}")
                recorded[row[0]] = (row[1], row[2])
            for member in names:
                if member == record_name:
                    continue
                if member not in recorded:
                    raise ValueError(f"Wheel member {member!r} missing from RECORD")
                digest_spec, size_str = recorded[member]
                raw = archive.read(member)
                if size_str and int(size_str) != len(raw):
                    raise ValueError(
                        f"RECORD size mismatch for {member}: listed {size_str}, actual {len(raw)}"
                    )
                if digest_spec.startswith("sha256="):
                    expected_b64 = digest_spec.split("=", 1)[1]
                    actual_b64 = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")
                    if actual_b64 != expected_b64:
                        raise ValueError(f"RECORD sha256 mismatch for {member}")

            # Locate and verify native _rust_core*.so binary architecture
            native_bins = [
                n for n in names
                if n.startswith("zero_ring_sim/_rust_core") and n.endswith(".so")
            ]
            if len(native_bins) != 1:
                raise ValueError(
                    f"Expected exactly one native zero_ring_sim/_rust_core*.so binary, found {native_bins}"
                )
            with tempfile.TemporaryDirectory(prefix="wheel-cross-check-") as tmp:
                extracted = Path(tmp) / Path(native_bins[0]).name
                extracted.write_bytes(archive.read(native_bins[0]))
                _verify_binary_arch(extracted, cross_arch)

    return wheel, version, platform


def check(folder: Path, *, cross_arch: str | None = None) -> None:
    wheel, version, _ = _verify_wheel_common(folder, cross_arch=cross_arch)
    if cross_arch is not None:
        print(
            f"Validated cross-compiled wheel {wheel.name} "
            f"(version={version}, arch={cross_arch}, zip/METADATA/RECORD/Mach-O OK)"
        )
        return

    with tempfile.TemporaryDirectory(prefix="wheel-smoke-") as tmp:
        work = Path(tmp)
        prefix = work / "venv"
        venv.create(prefix, with_pip=True)
        scripts = prefix / ("Scripts" if os.name == "nt" else "bin")
        python = scripts / ("python.exe" if os.name == "nt" else "python")
        # No toolchain, editable install, source path or user-site packages.
        env = os.environ.copy()
        for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PYTEST_ADDOPTS"):
            env.pop(key, None)
        env.update(PATH=os.pathsep.join([str(scripts), os.defpath]), MPLBACKEND="Agg",
                   MPLCONFIGDIR=str(work / "mpl"), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")

        def run(*args):
            subprocess.run([python, "-I", *args], cwd=work, env=env, check=True)

        run("-m", "pip", "install", "--only-binary=:all:", str(wheel), "pytest>=8")
        run("-m", "pip", "check")
        run("-c", PROBE, version)
        # pyproject.toml injects src/ into pytest's import path in a checkout.
        # Copy just the unmodified test file and give pytest an empty config.
        shutil.copyfile(TEST, work / TEST.name)
        (work / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
        run("-m", "pytest", "-v", "-c", "pytest.ini", "--noconftest",
            "--junitxml=report.xml", TEST.name)
        cases = ET.parse(work / "report.xml").findall(".//testcase")
        if not cases or any(case.find("skipped") is not None for case in cases):
            raise RuntimeError("Native parity tests must run without skips")
        print(f"Validated {wheel.name} with {len(cases)} parity tests")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Verify native or cross-compiled zero-ring-sim release wheels."
    )
    parser.add_argument("folder", type=Path, help="Directory containing exactly one .whl file")
    parser.add_argument(
        "--cross-arch",
        default=None,
        help="Static cross-compiled wheel verification mode for target arch (e.g. arm64)",
    )
    args = parser.parse_args(argv)
    check(args.folder, cross_arch=args.cross_arch)


if __name__ == "__main__":
    main()
