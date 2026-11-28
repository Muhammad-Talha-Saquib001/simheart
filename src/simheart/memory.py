"""Free-memory checks for long runs (standard library only, so any process can use it).

``meminfo`` reads /proc/meminfo (Linux and WSL); ``safe_workers`` sizes a process pool to the
memory that is free now.
"""

import os
from pathlib import Path


def meminfo() -> dict[str, float]:
    """MemAvailable and swap used, in GB."""
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, rest = line.split(":", 1)
        values[key] = int(rest.split()[0]) / 1024**2
    return {
        "available": values["MemAvailable"],
        "swap_used": values["SwapTotal"] - values["SwapFree"],
    }


def safe_workers(
    per_worker_gb: float,
    reserve_gb: float = 2.0,
    available_gb: float | None = None,
    cap: int | None = None,
) -> int:
    """How many worker processes fit in free memory, keeping ``reserve_gb`` for the rest.

    At least 1, at most ``cap`` (default: one less than the number of CPU cores).
    """
    if available_gb is None:
        available_gb = meminfo()["available"]
    if cap is None:
        cap = max(1, (os.cpu_count() or 2) - 1)
    return max(1, min(cap, int((available_gb - reserve_gb) // per_worker_gb)))
