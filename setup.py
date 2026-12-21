"""Optional setuptools C++20 extension build for trade_learning.market._fast_replay.

Zero third-party C++ headers are required: ``_fast_replay.cpp`` uses only the
standard CPython C-API buffer protocol (``<Python.h>``) and the C++20 STL.
Because the extension is marked ``optional=True``, environments without a C++20
compiler fall back cleanly to the pure-Python reference implementation unless
``TCLT_REQUIRE_CPP=1`` is set in the environment.
"""

from __future__ import annotations

import os
import sys
import warnings

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.errors import CompileError, LinkError, PlatformError

_POSIX_CXX_FLAGS = [
    "-std=c++20",
    "-O3",
    "-ffp-contract=off",
    "-Wall",
    "-Wextra",
    "-Wpedantic",
]
_MSVC_CXX_FLAGS = [
    "/std:c++20",
    "/O2",
    "/fp:precise",
    "/W4",
]


class _OptionalBuildExt(build_ext):
    """Build C++20 extension with portable compiler flags and graceful fallback."""

    def build_extensions(self) -> None:
        is_msvc = self.compiler.compiler_type == "msvc"
        flags = _MSVC_CXX_FLAGS if is_msvc else _POSIX_CXX_FLAGS
        if not is_msvc and hasattr(self.compiler, "compiler_so"):
            self.compiler.compiler_so = [
                arg
                for arg in self.compiler.compiler_so
                if arg != "-Wstrict-prototypes"
            ]
        # Some macOS Python builds export a relative search path from the
        # CPython source tree. It is valid there but absent in wheel builds.
        if sys.platform == "darwin" and not os.path.isdir("Modules/_hacl"):
            for name in ("linker_so", "linker_so_cxx"):
                args = getattr(self.compiler, name, None)
                if args and "-LModules/_hacl" in args:
                    setattr(self.compiler, name, [arg for arg in args if arg != "-LModules/_hacl"])
        for ext in self.extensions:
            ext.extra_compile_args = list(flags)
        super().build_extensions()

    def build_extension(self, ext: Extension) -> None:
        require_cpp = os.environ.get("TCLT_REQUIRE_CPP", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        try:
            super().build_extension(ext)
        except (CompileError, LinkError, PlatformError, OSError) as exc:
            if getattr(ext, "optional", False) and not require_cpp:
                warnings.warn(
                    f"Optional C++20 extension {ext.name!r} failed to build "
                    f"({exc}); falling back to pure-Python replay backend.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return
            raise


def _get_ext_modules() -> list[Extension]:
    if os.environ.get("TCLT_DISABLE_CPP", "").strip().lower() in {"1", "true", "yes"}:
        return []
    return [
        Extension(
            name="trade_learning.market._fast_replay",
            sources=["src/trade_learning/market/_fast_replay.cpp"],
            language="c++",
            optional=True,
        )
    ]


setup(
    ext_modules=_get_ext_modules(),
    cmdclass={"build_ext": _OptionalBuildExt},
)
