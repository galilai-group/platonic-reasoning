"""The Platonic Reasoning library: domains, anchors, few-pair maps, Platonic View Search and readers.

Needs ``prh`` (prh-proof), installed or as a checkout next to this repository or at ``$PRH_PROOF``.
"""

import os
import sys
from pathlib import Path

PRH_PROOF = Path(os.environ.get("PRH_PROOF", Path(__file__).resolve().parents[2] / "prh-proof"))
if PRH_PROOF.is_dir() and str(PRH_PROOF) not in sys.path:
    sys.path.insert(0, str(PRH_PROOF))
