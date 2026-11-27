"""Force a headless Qt platform before the test process loads conftests."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["QT_QPA_PLATFORMTHEME"] = "generic"
