"""C++ takip motorunu derler: python setup.py build_ext --inplace"""

import sys

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

flags = ["/O2", "/utf-8"] if sys.platform == "win32" else ["-O3"]
setup(
    name="ufuk",
    packages=[],
    ext_modules=[
        Pybind11Extension(
            "ufuk._tracker", ["cpp/tracker.cpp"], cxx_std=17, extra_compile_args=flags
        )
    ],
)
