"""
Contains general functions for cuda estimation on gpu.

Created on Mon Dec  4 14:34:33 2023

@author: MLechner

# -*- coding: utf-8 -*-
"""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from typing import Any

import numpy as np

try:
    import torch     # type: ignore[import]
except (ImportError, OSError):
    torch = None     # type: ignore[assignment]


def require_torch() -> Any:
    """Return torch if available; otherwise raise a CUDA-specific error."""
    if torch is None:
        raise ImportError('CUDA functionality requires PyTorch. Install torch or run with '
                          'int_cfg.cuda=False.'
                          )
    return torch


def torch_available() -> bool:
    """Return True if PyTorch is importable."""
    return torch is not None


def selected_cuda_devices(limit: int | None = None) -> tuple[torch.device, ...]:
    """Select visible CUDA devices for this run, starting with the caller's current device."""
    if torch is None or not torch.cuda.is_available():
        return ()
    count = torch.cuda.device_count()
    if count == 0:
        return ()

    try:
        current = torch.cuda.current_device()
    except AssertionError:
        current = 0
    if not 0 <= current < count:
        current = 0
    indices = [current, *(index for index in range(count) if index != current)]
    return tuple(torch.device('cuda', index) for index in indices[:limit])


def run_on_devices[Result](devices: tuple[torch.device, ...],
                           worker: Callable[[int, torch.device], Result], *,
                           executor: ThreadPoolExecutor | None = None) -> list[Result]:
    """Run one worker per selected device and return results in device order."""
    if not devices:
        return []

    def run(index: int) -> Result:
        device = devices[index]
        binding = torch.cuda.device(device) if device.type == 'cuda' else nullcontext()
        with binding:
            return worker(index, device)

    if len(devices) == 1:
        return [run(0)]

    # PyTorch's autocast setting is thread-local. Preserve the precision of a one-device run.
    kind = devices[0].type
    amp = torch.is_autocast_enabled() if kind == 'cuda' else torch.is_autocast_enabled(kind)
    dtype = None
    if amp:
        dtype = (torch.get_autocast_dtype(kind) if hasattr(torch, 'get_autocast_dtype')
                 else torch.get_autocast_gpu_dtype())
    cache_enabled = torch.is_autocast_cache_enabled()
    inference = torch.is_inference_mode_enabled()
    grad_enabled = torch.is_grad_enabled()

    def run_thread(index: int) -> Result:
        with (torch.inference_mode(inference), torch.set_grad_enabled(grad_enabled),
              torch.autocast(kind, dtype=dtype, enabled=amp, cache_enabled=cache_enabled)):
            return run(index)

    if executor is not None:
        return list(executor.map(run_thread, range(len(devices))))
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        return list(pool.map(run_thread, range(len(devices))))


def tdtype(type_: str = 'float', precision: int = 32) -> torch.dtype:
    """Set precision and type of torch tensor."""
    require_torch()  # Raises error if torch import failed
    match type_:
        case 'bool':
            return torch.bool

        case 'int':
            match precision:
                case 8: return torch.int8
                case 16: return torch.int16
                case 32: return torch.int32
                case 64: return torch.int64
                case _: raise ValueError('Precision for int must be 8, 16, 32, or 64')
        case 'float':
            match precision:
                case 16: return torch.float16
                case 32: return torch.float32
                case 64: return torch.float64
                case _: raise ValueError('Precision for float must be 16, 32, or 64')
        case _:
            raise TypeError('type_ must be bool, int, or float.')


def split_into_batches(data_size: int, batch_max_size: int) -> list[np.integer]:
    """
    Split a dataset into batches of indices.

    Parameters
    ----------
    data_size : int
        Size of the dataset.

    batch_max : int
        Maximum size of each batch.

    Returns
    -------
    list of tuples
        Each tuple contains indices for a batch.
    """
    indices = np.arange(data_size)
    batches = [tuple(indices[i:i + batch_max_size]) for i in range(0, data_size, batch_max_size)]

    return batches
