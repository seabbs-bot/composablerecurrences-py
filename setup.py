import sys

from setuptools import Extension, setup

if sys.platform == "win32":
    compile_args = ["/O2", "/std:c11"]
    libraries: list[str] = []
else:
    compile_args = ["-O3", "-std=c99", "-Wall", "-Wextra"]
    libraries = ["m"]

ext_modules = [
    Extension(
        name="composablerecurrences._smc",
        sources=["src/composablerecurrences/_smc.c"],
        include_dirs=["src/composablerecurrences/include"],
        depends=["src/composablerecurrences/include/composablerecurrences.h"],
        extra_compile_args=compile_args,
        libraries=libraries,
    )
]

setup(ext_modules=ext_modules)
