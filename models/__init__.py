"""HISMAC model and official ablation variants."""

from .hismac import HippoConfig, HippoSNNModel

HISMAC = HippoSNNModel

__all__ = ["HISMAC", "HippoConfig", "HippoSNNModel"]
