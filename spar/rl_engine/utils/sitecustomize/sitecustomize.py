"""Interpreter startup hooks for distributed Ray/FSDP workers.

1. Optional forward-compatibility CUDA library preloading when ``SPAR_CUDA_COMPAT_DIR``
   is configured in the worker environment (useful when a cu13 PyTorch build runs on a host
   with an older NVIDIA driver).
2. Pre-sizes the process file-descriptor table while single-threaded to avoid kernel
   ``expand_fdtable`` RCU pauses under bursty gRPC / Ray / vLLM traffic.
"""
from __future__ import annotations

import ctypes
import glob
import os
import resource


def configure_worker_environment() -> None:
    """Optionally preload CUDA forward-compat libraries and append extra binaries for Ray workers."""
    compat = os.environ.get("SPAR_CUDA_COMPAT_DIR", "").strip()
    if compat and os.path.isdir(compat):
        ld = os.environ.get("LD_LIBRARY_PATH", "")
        if compat not in ld.split(":"):
            os.environ["LD_LIBRARY_PATH"] = compat + (":" + ld if ld else "")
        for lib in sorted(glob.glob(os.path.join(compat, "libcuda.so*")), reverse=True):
            try:
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                break
            except OSError:
                pass

    extra_bin = os.environ.get("SPAR_EXTRA_BIN_DIR", "").strip()
    if extra_bin and os.path.isdir(extra_bin):
        path = os.environ.get("PATH", "")
        if extra_bin not in path.split(":"):
            os.environ["PATH"] = extra_bin + (":" + path if path else "")


configure_worker_environment()


class FDTable:
    """Presize the process file-descriptor table while single-threaded at interpreter startup."""

    FD_TABLE_SIZE = 16384

    @staticmethod
    def presize() -> None:
        """Grow the FD table to ``FD_TABLE_SIZE`` (or the soft limit) before spawning threads."""
        last_fd = min(FDTable.FD_TABLE_SIZE, resource.getrlimit(resource.RLIMIT_NOFILE)[0]) - 1
        fd = os.open(os.devnull, os.O_RDONLY)
        try:
            if fd < last_fd:
                os.dup2(fd, last_fd, inheritable=False)
        finally:
            os.close(fd)


FDTable.presize()
