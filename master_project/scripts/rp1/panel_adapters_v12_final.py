"""Current v12 interface; retains frozen initial modules for historical replay.

Use this entry for future experiments. It applies the recorded native-threshold
and JSON scalar repairs; source methods, weights and selection remain unchanged.
"""
from panel_adapters_v12 import *
from repair_panel_runtime_v12 import Adapter as _Final

embed=_Final.embed
Detector=_Final.Detector
restoration=_Final.restoration
