"""Pre-flight and dry-run packaging for the locked OceanWaterBench RQ3 campaign.

This package deliberately has no execution path that trains an LSTM or reads the
Test file.  It validates inputs, exposes the common RQ3 metric wrapper, and
constructs (but does not train) the locked model.
"""

__version__ = "1.46"

from .metrics import CommonEvaluator, evaluate_common
from .runner import CampaignRunner

__all__ = ["CampaignRunner", "CommonEvaluator", "evaluate_common", "__version__"]
