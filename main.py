"""Entry point. No args: launch UI. Subcommands: check, demo, test, build-cpp, bench."""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CPP = HERE / "cpp"
COMMANDS = {
    "run": [sys.executable, "-m", "streamlit", "run", str(HERE / "app.py")],
    "test": [sys.executable, "-m", "pytest", str(HERE / "test_all.py"), "-q"],
}


REQUIRED = ["numpy", "pandas", "scikit-learn", "joblib", "PyYAML", "streamlit", "plotly", "pytest"]
OPTIONAL = ["xgboost", "fastf1", "paho-mqtt", "pybind11", "cmake"]


def check() -> int:
    """Environment, package versions, C++ availability. Non-zero if a required package is missing."""
    from importlib import metadata
    sys.path.insert(0, str(HERE))
    import data

    def version(name: str) -> str | None:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    print(f"Python {platform.python_version()} on {data.environment()} ({platform.machine()})"
          + ("" if sys.version_info >= (3, 12) else "  [warning: Python 3.12 is the target]"))
    missing = [n for n in REQUIRED if not version(n)]
    for n in REQUIRED:
        print(f"  {n:<14}{version(n) or 'MISSING'}")
    print("optional:")
    for n in OPTIONAL:
        print(f"  {n:<14}{version(n) or 'not installed'}")
    print(f"  compiler      {next((c for c in ('g++', 'c++', 'cl') if shutil.which(c)), 'not found')}")
    built, active = data._load_accel(), data.cpp_module()
    print("C++ acceleration: " + ("active" if active else "built but disabled" if built
                                  else "not built (python main.py build-cpp)"))
    print(f"data dir: {data.data_dir()}")
    return 1 if missing else 0


def demo() -> int:
    sys.path.insert(0, str(HERE))
    import data
    for sid in data.create_demo():
        print(sid)
    print("Launch the app, choose FSAE, and tick 'Include synthetic test data'.")
    return 0


def build_cpp() -> int:
    try:
        import pybind11
    except ImportError:
        sys.exit("pybind11 not installed: pip install pybind11 cmake")
    if not shutil.which("cmake"):
        sys.exit("cmake not found: pip install cmake (or install it for your OS)")
    code = subprocess.call(["cmake", "-S", str(CPP), "-B", str(CPP / "build"),
                            f"-Dpybind11_DIR={pybind11.get_cmake_dir()}"])
    return code or subprocess.call(["cmake", "--build", str(CPP / "build"), "--config", "Release"])


def bench() -> int:
    """Python reference vs C++ for the three routines (best of 5, wall clock)."""
    import numpy as np
    sys.path.insert(0, str(HERE))
    import data
    m = data.cpp_module()
    if m is None:
        print("C++ module not built or disabled; run: python main.py build-cpp")
        return 0
    rng = np.random.default_rng(0)
    print(f"{'routine':<14}{'n':>10}{'python ms':>12}{'c++ ms':>10}{'speedup':>9}{'max |diff|':>13}")
    for n in (10_000, 1_000_000):
        t = np.cumsum(rng.uniform(0.01, 0.03, n))
        y = np.sin(t) + rng.normal(0, 0.05, n)
        cases = [("smooth(w=9)", lambda: data.smooth_ref(y, 9), lambda: m.moving_average(y, 9)),
                 ("cumtrapz", lambda: data.cumtrapz_ref(y, t), lambda: m.cumtrapz(y, t)),
                 ("gradient", lambda: data.gradient_ref(y, t), lambda: m.gradient(y, t))]
        for name, py_fn, cpp_fn in cases:
            best = []
            for fn in (py_fn, cpp_fn):
                runs = []
                for _ in range(5):
                    t0 = time.perf_counter()
                    out = fn()
                    runs.append(time.perf_counter() - t0)
                best.append((min(runs) * 1000, out))
            (pms, pout), (cms, cout) = best
            print(f"{name:<14}{n:>10}{pms:>12.2f}{cms:>10.2f}{pms / cms:>8.1f}x"
                  f"{np.abs(pout - cout).max():>13.1e}")
    return 0


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "run"
    if cmd == "check":
        return check()
    if cmd == "demo":
        return demo()
    if cmd == "build-cpp":
        return build_cpp()
    if cmd == "bench":
        return bench()
    if cmd not in COMMANDS:
        sys.exit(f"unknown command '{cmd}'; use: run, test, check, demo, build-cpp, bench")
    return subprocess.call(COMMANDS[cmd], cwd=HERE)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
