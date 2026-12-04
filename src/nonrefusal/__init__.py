"""nonrefusal: self-belief training experiments and the Kim et al. replication.

NONREFUSAL_GPU_MEM_FRACTION (optional, e.g. 0.42): caps this process's CUDA caching allocator
at that fraction of device memory. On unified-memory machines (DGX Spark) several workers share
the system RAM; the cap turns an overrun into a catchable CUDA OOM (ChatGenerator halves its
batch) instead of exhausting the host.
"""
import os as _os

if _os.environ.get("NONREFUSAL_GPU_MEM_FRACTION"):
    import torch as _torch

    if _torch.cuda.is_available():
        _torch.cuda.set_per_process_memory_fraction(float(_os.environ["NONREFUSAL_GPU_MEM_FRACTION"]))
