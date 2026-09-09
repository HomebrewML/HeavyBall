"""HeavyBall execution tests require the supported CUDA training path."""

import subprocess
import sys
import textwrap

import numpy as np
import torch


def reference_input(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value


def assert_reference_close(actual, expected, **kwargs):
    np.testing.assert_allclose(reference_input(actual), reference_input(expected), **kwargs)


def assert_device_failure(source, diagnostic):
    source = "import torch\nimport heavyball as hb\ntorch.set_default_device('cuda')\n" + textwrap.dedent(source)
    result = subprocess.run([sys.executable, "-c", source + "\ntorch.cuda.synchronize()\n"],
                            capture_output=True, text=True)
    assert result.returncode != 0, "expected a fatal CUDA contract error"
    assert f"Assertion `{diagnostic}" in result.stderr, result.stdout + result.stderr

if not torch.cuda.is_available():
    raise RuntimeError("HeavyBall execution tests require a CUDA GPU")

torch.set_default_device("cuda")
