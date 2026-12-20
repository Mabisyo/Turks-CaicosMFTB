"""Build the C++ core (``etf_core`` pybind11 module + native tests) and copy the
extension into ``src/etf_system`` so the Python package can import it.

Usage::

    python scripts/build_cpp.py            # configure, build, copy, run ctest
    python scripts/build_cpp.py --clean    # wipe cpp/build first
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CPP_DIR = ROOT / "cpp"
BUILD_DIR = CPP_DIR / "build"
PKG_DIR = ROOT / "src" / "etf_system"


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd or ROOT), check=True)


def _find_tool(name: str) -> str | None:
    """Locate a console script that pip installed outside PATH (e.g. ninja)."""
    found = shutil.which(name)
    if found:
        return found
    import site
    candidates = [
        Path(site.getusersitepackages()).parent / "Scripts" / f"{name}.exe",
        Path(sys.executable).parent / "Scripts" / f"{name}.exe",
        Path(sys.executable).parent / "Scripts" / name,
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def build(clean: bool = False, run_tests: bool = True) -> None:
    if clean and BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    ninja = _find_tool("ninja")
    generator = ["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}"] if ninja else []
    pybind_dir = subprocess.check_output([sys.executable, "-m", "pybind11", "--cmakedir"], text=True).strip()
    configure = [
        sys.executable, "-m", "cmake", "-S", str(CPP_DIR), "-B", str(BUILD_DIR),
        *generator,
        "-DCMAKE_BUILD_TYPE=Release",
        f"-Dpybind11_DIR={pybind_dir}",
        f"-DPython_EXECUTABLE={sys.executable}",
    ]
    run(configure)
    run([sys.executable, "-m", "cmake", "--build", str(BUILD_DIR), "--parallel"])
    copied = []
    for ext in BUILD_DIR.glob("etf_core*.pyd"):
        target = PKG_DIR / ext.name
        shutil.copy2(ext, target)
        copied.append(target.name)
    for ext in BUILD_DIR.glob("etf_core*.so"):
        target = PKG_DIR / ext.name
        shutil.copy2(ext, target)
        copied.append(target.name)
    if not copied:
        raise RuntimeError("built extension not found in build directory")
    print("Copied extension:", ", ".join(copied))
    if run_tests:
        run([sys.executable, "-m", "cmake", "--build", str(BUILD_DIR), "--target", "etf_core_tests"])
        test_exe = BUILD_DIR / ("etf_core_tests.exe" if os.name == "nt" else "etf_core_tests")
        run([str(test_exe)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--no-tests", action="store_true")
    args = parser.parse_args()
    build(clean=args.clean, run_tests=not args.no_tests)
