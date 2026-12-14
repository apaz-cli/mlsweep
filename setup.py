import os
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py


class CleanBuildPy(build_py):
    """Build the package into an empty directory.

    setuptools copies into build/lib over what an earlier build left there, so a
    module deleted since (and stale bytecode) would ship in the wheel.
    """

    def run(self) -> None:
        shutil.rmtree(os.path.join(self.build_lib, "mlsweep"), ignore_errors=True)
        super().run()


setup(cmdclass={"build_py": CleanBuildPy})
