"""Pytest configuration ensuring NumPy loads before PyTorch on Windows."""

import numpy as _np  # noqa: F401
import torch as _torch  # noqa: F401
