"""Evaluate a single trained checkpoint across all 7 FoveaYOLO / SAHI / Dense-1280 policies.

Example:
    python scripts/eval_policies.py --weights weights/visdrone_small/s_fovea_p2_dualview_s0_best.pt \
        --val-images datasets/VisDrone/VisDrone2019-DET-val/images \
        --output outputs/eval_single
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from foveayolo.gpu_engine import main  # noqa: E402

if __name__ == "__main__":
    main()
