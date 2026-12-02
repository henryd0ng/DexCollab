"""M0 acceptance checks: imports, actual CUDA operations and offscreen rendering."""

import importlib
import sys

import pytest

from dexcollab.utils.hardware import DEPENDENCIES, cuda_matmul_check, render_check


def test_isolated_python_environment():
    assert sys.prefix != sys.base_prefix


@pytest.mark.parametrize("module", DEPENDENCIES)
def test_runtime_dependency_import(module):
    assert importlib.import_module(module) is not None


def test_cuda_matmul_matches_cpu():
    report = cuda_matmul_check()
    assert report["finite"]
    assert report["relative_frobenius_error"] < 1e-5
    assert report["elapsed_ms"] > 0


def test_mujoco_offscreen_render():
    report = render_check()
    assert report["backend"] in {"egl", "osmesa"}
    assert report["shape"] == [120, 160, 3]
    assert report["pixel_std"] > 1
