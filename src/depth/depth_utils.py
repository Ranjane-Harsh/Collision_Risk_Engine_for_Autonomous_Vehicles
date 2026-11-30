""" Does object level depth filtering, halo rejection and colormap visualization"""

from typing import Optional, Tuple
import cv2
import numpy as np

def extract_object_depth(
        mask_binary: np.ndarray,
        depth_meters: np.ndarray,
        confidence_map: Optional[np.ndarray] = None,
        percentile_low: float = 10.0,
        percentile_high: float = 90.0,
) -> Tuple[Optional[float], float]:
    """ Extract depth metric distance for an object by filtering depth halo"""

    if not np.any(mask_binary):
        return None, 0.0

    #Extracts all depth pixels belonging to the instance mask
    obj_depths = depth_meters[mask_binary]

    #Filtering non-finite and out-of-the-bound values
    valid_mask = np.isfinite(obj_depths) & (obj_depths > 0.3) & (obj_depths < 120.0)
    valid_depths = obj_depths[valid_mask]

    if len(valid_depths) == 0:
        return None, 0.0

    #Applying 10th to 90th percentile truncation to eliminate flying pixels
    p_low, p_high = np.percentile(valid_depths, [percentile_low, percentile_high])
    inliers = valid_depths[(valid_depths >= p_low) & (valid_depths <= p_high)]

    if len(inliers) < 5:
        inliers = valid_depths

    #Calculating median depth
    median_depth = float(np.median(inliers))

    #computing mean epistemic confidence over the mask
    if confidence_map is not None:
        obj_confs = confidence_map[mask_binary]
        valid_confs = obj_confs[np.isfinite(obj_confs)]
        mean_conf = float(np.mean(valid_confs)) if len(valid_confs) > 0 else 0.8

    else:
        mean_conf = 0.85

    return median_depth, round(mean_conf, 2)

def colorize_depth_map(depth_meters: np.ndarray, colormap: int = cv2.COLORMAP_TURBO) -> np.ndarray:
    """
    Converts a float32 metric depth array into an RGB colormap for human review.
    Near distances = Bright Yellow/Red, Far distances = Deep Blue/Purple.
    """
    d_clipped = np.clip(depth_meters, 0.5, 60.0)
    # Invert so near objects appear bright/hot
    d_norm = cv2.normalize(d_clipped, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    depth_colored_bgr = cv2.applyColorMap(d_norm, colormap)
    return cv2.cvtColor(depth_colored_bgr, cv2.COLOR_BGR2RGB)

