"""Peak device-memory probe for runner instrumentation.

JAX's BFC allocator tracks cumulative peak bytes since process start via
``Device.memory_stats()``. On the CPU backend the call returns ``None``
(or is unavailable), in which case we surface ``0`` so callers can record
a uniform integer field across all backends.

Set ``XLA_PYTHON_CLIENT_PREALLOCATE=false`` before importing JAX so the
reported peak reflects real usage rather than the 75%% reservation.
"""
from __future__ import annotations


def peak_bytes_in_use() -> int:
    """Cumulative peak device-memory bytes since process start; 0 if unavailable."""
    try:
        import jax

        devices = jax.devices()
        if not devices:
            return 0
        stats = devices[0].memory_stats()
        if stats is None:
            return 0
        return int(stats.get("peak_bytes_in_use", 0))
    except Exception:
        return 0
