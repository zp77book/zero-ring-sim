"""Stage the native source package without changing the editable checkout."""

import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CRATE = Path("crates/zero-ring-core")


def stage(dest: Path) -> str:
    root = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    native = (ROOT / CRATE / "pyproject.toml").read_text(encoding="utf-8")
    cargo = tomllib.loads((ROOT / CRATE / "Cargo.toml").read_text(encoding="utf-8"))
    project, extension = map(tomllib.loads, (root, native))
    version = project["project"]["version"]
    if version != extension["project"]["version"] or version != cargo["package"]["version"]:
        raise ValueError("Root, PyO3 and Cargo versions must match")
    for key in ("name", "requires-python", "dependencies", "scripts"):
        if project["project"][key] != extension["project"][key]:
            raise ValueError(f"Inconsistent package field: {key}")
    if os.environ.get("GITHUB_EVENT_NAME") == "push":
        tag = os.environ["GITHUB_REF_NAME"]
        if tag != f"v{version}":
            raise ValueError(f"Tag {tag} does not match package version v{version}")

    # Use the root project metadata and the crate's PEP 517 backend. The
    # editable checkout keeps setuptools for machines without a Rust toolchain.
    config = native.split("[project]", 1)[0] + root[root.index("[project]"):]
    if tomllib.loads(config)["build-system"]["build-backend"] != "maturin":
        raise ValueError("Expected the maturin build backend")
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "src", CRATE.as_posix(), "tests",
         "scripts/run_all.py", "LICENSE", "README.md", "requirements.txt"], cwd=ROOT
    )
    dest.mkdir(parents=True, exist_ok=False)
    for name in files.decode("utf-8").rstrip("\0").split("\0"):
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, path)
    (dest / "pyproject.toml").write_text(config, encoding="utf-8", newline="\n")
    return version


if __name__ == "__main__":
    version = stage(Path(sys.argv[1]))
    print(f"Staged zero-ring-sim {version}")
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            print(f"version={version}", file=output)
