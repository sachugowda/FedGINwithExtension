# =============================================================================
# src/fl_utils.py - Federated Learning Utilities (stub for 2D project)
# =============================================================================
"""
This module previously contained federated learning utilities for the 2D WHS
experiments. For the current use-case (centralized + binary experiments),
these helpers are not strictly required, but the file is provided as a stub to
avoid import errors in any FL-related scripts.

If you later need full FL functionality, this file can be expanded following
the original implementation.
"""

from typing import Any, Dict, List


def aggregate_state_dicts(state_dicts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Simple FedAvg-style aggregation of model state dicts.

    Args:
        state_dicts: list of PyTorch state_dicts from different clients.
    Returns:
        Aggregated state_dict (arithmetic mean of parameters).
    """
    if not state_dicts:
        return {}

    agg = {}
    keys = state_dicts[0].keys()
    for k in keys:
        tensors = [sd[k].float() for sd in state_dicts]
        agg[k] = sum(tensors) / float(len(tensors))
    return agg


__all__ = ["aggregate_state_dicts"]

