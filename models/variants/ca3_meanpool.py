"""S4 mean-pool CA3 variant."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from official_variants import HippoConfig
from official_variants import MeanPoolCA3HippoSNNModel as HippoSNNModel

__all__ = ["HippoConfig", "HippoSNNModel"]
