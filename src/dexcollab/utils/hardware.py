"""Real hardware smoke checks used by tests and the M0 audit log."""

import importlib
import importlib.metadata
import os
import platform
import sys
import time

# MuJoCo selects its OpenGL implementation when it is first imported.
os.environ.setdefault("MUJOCO_GL", "egl")

DEPENDENCIES = {
    "torch": "torch",
    "gymnasium": "gymnasium",
    "mujoco": "mujoco",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "scipy": "scipy",
    "yaml": "PyYAML",
    "numpy": "numpy",
}


def package_versions():
    """Import each runtime dependency; version metadata alone is insufficient."""
    versions = {}
    for module, distribution in DEPENDENCIES.items():
        importlib.import_module(module)
        versions[module] = importlib.metadata.version(distribution)
    return versions


def cuda_matmul_check():
    """Execute a synchronized CUDA matmul and compare against a CPU FP64 reference."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("M0 requires a working CUDA device; CUDA is unavailable")
    generator = torch.Generator(device="cpu").manual_seed(42)
    left = torch.randn(512, 512, generator=generator)
    right = torch.randn(512, 512, generator=generator)
    reference = left.double() @ right.double()
    left_gpu, right_gpu = left.cuda(), right.cuda()
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        left_gpu @ right_gpu  # Force kernel initialization before timing.
        torch.cuda.synchronize()
        start = time.perf_counter()
        product = left_gpu @ right_gpu
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    actual = product.cpu().double()
    if not torch.isfinite(actual).all():
        raise AssertionError("CUDA matmul returned nonfinite values")
    torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-4)
    relative_error = (actual - reference).norm() / reference.norm()
    return {
        "device": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "compiled_architectures": torch.cuda.get_arch_list(),
        "torch_cuda_version": torch.version.cuda,
        "shape": [512, 512],
        "dtype": "float32",
        "elapsed_ms": elapsed_ms,
        "max_absolute_error": (actual - reference).abs().max().item(),
        "relative_frobenius_error": relative_error.item(),
        "finite": True,
    }


def render_check():
    """Render a self-contained scene without a display or downloaded assets."""
    import mujoco
    import numpy as np

    xml = """
    <mujoco>
      <visual><global offwidth="160" offheight="120"/></visual>
      <worldbody>
        <light pos="0 -1 3" dir="0 0 -1"/>
        <geom type="plane" size="2 2 .1" rgba=".3 .3 .3 1"/>
        <geom type="sphere" pos="0 0 .3" size=".3" rgba=".9 .2 .1 1"/>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0, 0, 0.2]
    camera.distance = 2.0
    camera.azimuth = 90
    camera.elevation = -25
    with mujoco.Renderer(model, height=120, width=160) as renderer:
        renderer.update_scene(data, camera=camera)
        pixels = renderer.render().copy()
    if pixels.shape != (120, 160, 3) or pixels.dtype != np.uint8:
        raise AssertionError(f"Unexpected RGB output: {pixels.shape}, {pixels.dtype}")
    if float(pixels.std()) <= 1.0:
        raise AssertionError("Offscreen rendering produced a blank image")
    return {
        "backend": os.environ["MUJOCO_GL"],
        "shape": list(pixels.shape),
        "dtype": str(pixels.dtype),
        "pixel_min": int(pixels.min()),
        "pixel_max": int(pixels.max()),
        "pixel_std": float(pixels.std()),
    }


def hardware_report():
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "isolated_environment": sys.prefix != sys.base_prefix,
        "packages": package_versions(),
        "cuda": cuda_matmul_check(),
        "mujoco_render": render_check(),
    }
