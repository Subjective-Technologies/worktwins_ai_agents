import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# The workfootprint package and the datasource plugin, as laid out in the bundle.
WFP = Path(os.environ.get("WORKFOOTPRINT_DIR") or ROOT / "subjective_workfootprint")
sys.path.insert(0, str(WFP))
