"""Dual-engine backend selector (`rust` via PyO3 `_rust_core` or pure `python`)."""

from __future__ import annotations

from typing import Literal

BackendName = Literal["auto", "rust", "python"]

try:
    from . import _rust_core as rust_core  # type: ignore[attr-defined]

    HAS_RUST_CORE: bool = True
except ImportError:
    rust_core = None
    HAS_RUST_CORE = False


def use_rust(backend: BackendName = "auto") -> bool:
    if backend == "python":
        return False
    if backend == "rust":
        if not HAS_RUST_CORE:
            raise RuntimeError(
                "Requested backend='rust', but native extension `zero_ring_sim._rust_core` is not built. "
                "Build it with `maturin develop --release --manifest-path crates/zero-ring-core/Cargo.toml --features python`."
            )
        return True
    if backend == "auto":
        return HAS_RUST_CORE
    raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'rust', or 'python'")
