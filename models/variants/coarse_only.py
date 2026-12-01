"""S4 coarse-only EC branch variant."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from official_variants import CoarseOnlyHippoSNNModel as HippoSNNModel
from official_variants import HippoConfig

__all__ = ["HippoConfig", "HippoSNNModel"]
