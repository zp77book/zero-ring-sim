"""Install one native wheel in isolation and run the repository's parity suite.

Run with Python 3.12 from any directory: python .github/scripts/check_wheel.py dist
"""

import os
import shutil
import subprocess
import sys
import tempfile
import venv
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
TEST = ROOT / "tests" / "test_rust_python_parity.py"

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


def check(folder: Path):
    wheels = list(folder.resolve().glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError(f"Expected exactly one native wheel, found {wheels}")
    wheel = wheels[0]
    name, version, interpreter, abi, platform = wheel.stem.split("-")
    if (name, interpreter, abi) != ("zero_ring_sim", "cp310", "abi3"):
        raise ValueError(f"Unexpected distribution or ABI: {wheel.name}")
    expected = os.environ.get("RELEASE_VERSION")
    if expected and version != expected:
        raise ValueError(f"Wheel version {version} does not match {expected}")
    if sys.platform == "linux" and "manylinux" not in platform:
        raise ValueError(f"Linux wheel lacks a manylinux tag: {platform}")
    with ZipFile(wheel) as archive:
        missing = {
            p.relative_to(ROOT / "src").as_posix()
            for p in (ROOT / "src/zero_ring_sim").rglob("*.py")
        } - set(archive.namelist())
        if missing:
            raise ValueError(f"Missing Python modules: {sorted(missing)}")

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


if __name__ == "__main__":
    check(Path(sys.argv[1]))
