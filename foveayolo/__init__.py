"""FoveaYOLO: Architecture-agnostic training & fixed-budget foveated zoom for aerial small-object detection."""

from .core import (
    FoveaPolicy,
    build_oracle_density,
    build_sahi_grid_windows,
    build_self_guided_density,
    infer_single_image_fovea,
    merge_cross_view_detections,
    select_topk_windows_from_grid,
)
from .dfl import (
    Direction2Config,
    Direction2DetectionLoss,
    NonUniformDFLoss,
    make_dfl_bins,
    patch_model_dfl_bins,
)

# Clean aliases matching the paper's terminology
SubStrideDFLConfig = Direction2Config
SubStrideDetectionLoss = Direction2DetectionLoss

__all__ = [
    "FoveaPolicy",
    "build_self_guided_density",
    "build_oracle_density",
    "build_sahi_grid_windows",
    "select_topk_windows_from_grid",
    "merge_cross_view_detections",
    "infer_single_image_fovea",
    "Direction2Config",
    "Direction2DetectionLoss",
    "SubStrideDFLConfig",
    "SubStrideDetectionLoss",
    "NonUniformDFLoss",
    "make_dfl_bins",
    "patch_model_dfl_bins",
]
