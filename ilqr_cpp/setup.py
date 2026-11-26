"""Builds ilqr_cpp._ilqr. Eigen 3 is found in EIGEN3_INCLUDE_DIR, or the usual system places
(apt: libeigen3-dev, brew: eigen)."""
import os
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

CANDIDATES = [os.environ.get("EIGEN3_INCLUDE_DIR", ""), "/usr/include/eigen3", "/usr/local/include/eigen3",
              "/opt/homebrew/include/eigen3"]
eigen = next((c for c in CANDIDATES if c and (Path(c) / "Eigen" / "Dense").exists()), None)
if eigen is None:
    raise SystemExit("Eigen 3 not found: install it (apt install libeigen3-dev) or set EIGEN3_INCLUDE_DIR")

ext = Pybind11Extension(
    "ilqr_cpp._ilqr", ["ilqr.cpp"],  # run from this folder (pip does)
    include_dirs=[eigen], cxx_std=17, depends=["ilqr.hpp"],
    extra_compile_args=[] if os.name == "nt" else ["-O3"],
)
setup(name="ilqr_cpp", version="0.1.0", packages=["ilqr_cpp"], package_dir={"ilqr_cpp": "."},
      ext_modules=[ext], cmdclass={"build_ext": build_ext}, zip_safe=False)
