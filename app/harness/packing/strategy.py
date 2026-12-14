"""PackStrategy protocol — one packing concern, one apply() step.

Swap implementations via the registry without rewriting send.py.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.harness.packing.state import PackState


@runtime_checkable
class PackStrategy(Protocol):
    """Pluggable packing step. Fail loud on invalid state; do not swallow errors."""

    name: str

    def apply(self, state: PackState) -> PackState:
        """Mutate or return a new PackState. Must leave ledger consistent when touching counts."""
        ...
