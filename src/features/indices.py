"""
Vegetation indices for satellite imagery analysis.

Provides normalized difference indices commonly used in remote sensing
to quantify vegetation health, moisture, and burn severity.
"""

import numpy as np
from typing import Optional
from src.config.logging import setup_logger

logger = setup_logger(__name__)


def ndvi(red: np.ndarray, nir: np.ndarray, safe_divide: bool = True) -> np.ndarray:
    """
    Compute Normalized Difference Vegetation Index (NDVI).

    NDVI quantifies vegetation greenness and health. Values range from -1 to 1:
    - NDVI > 0.7: Dense, healthy vegetation
    - 0.4 < NDVI ≤ 0.7: Moderate vegetation
    - NDVI ≤ 0.4: Sparse vegetation or bare soil (high fuel)

    Formula: NDVI = (NIR - Red) / (NIR + Red)

    Args:
        red: Red band reflectance (array, typically Sentinel-2 B4)
        nir: Near-infrared band reflectance (array, typically Sentinel-2 B8)
        safe_divide: If True, handle divide-by-zero by returning NaN

    Returns:
        NDVI array with same shape as input bands

    Raises:
        ValueError: If input arrays have different shapes

    Example:
        >>> red = np.array([[[100, 150], [120, 110]]])
        >>> nir = np.array([[[500, 600], [520, 510]]])
        >>> ndvi_result = ndvi(red, nir)
        >>> ndvi_result.shape
        (1, 2, 2)
    """
    if red.shape != nir.shape:
        raise ValueError(
            f"Band shapes do not match: red {red.shape} vs nir {nir.shape}"
        )

    logger.debug(f"Computing NDVI with shape {red.shape}")

    # Convert to float to avoid integer overflow
    red_float = red.astype(np.float32)
    nir_float = nir.astype(np.float32)

    denominator = nir_float + red_float

    if safe_divide:
        # Avoid divide-by-zero warnings; result is NaN where denominator is 0
        with np.errstate(divide="ignore", invalid="ignore"):
            result = (nir_float - red_float) / denominator
        logger.debug(f"NDVI computed with safe divide: {np.nanmean(result):.3f} mean")
    else:
        result = (nir_float - red_float) / denominator
        logger.debug(f"NDVI computed: {np.nanmean(result):.3f} mean")

    return result


def nbr(nir: np.ndarray, swir2: np.ndarray, safe_divide: bool = True) -> np.ndarray:
    """
    Compute Normalized Burn Ratio (NBR).

    NBR detects burn severity and is sensitive to charred vegetation.
    Values range from -1 to 1:
    - NBR > 0.5: Healthy vegetation
    - 0.1 < NBR ≤ 0.5: Moderate vegetation
    - NBR ≤ 0.1: Sparse or burned vegetation

    Formula: NBR = (NIR - SWIR2) / (NIR + SWIR2)

    Args:
        nir: Near-infrared band (typically Sentinel-2 B8)
        swir2: Shortwave infrared band (typically Sentinel-2 B12)
        safe_divide: If True, handle divide-by-zero by returning NaN

    Returns:
        NBR array with same shape as input bands

    Raises:
        ValueError: If input arrays have different shapes

    Example:
        >>> nir = np.array([[[500, 600], [520, 510]]])
        >>> swir2 = np.array([[[200, 250], [220, 210]]])
        >>> nbr_result = nbr(nir, swir2)
        >>> nbr_result.shape
        (1, 2, 2)
    """
    if nir.shape != swir2.shape:
        raise ValueError(
            f"Band shapes do not match: nir {nir.shape} vs swir2 {swir2.shape}"
        )

    logger.debug(f"Computing NBR with shape {nir.shape}")

    nir_float = nir.astype(np.float32)
    swir2_float = swir2.astype(np.float32)

    denominator = nir_float + swir2_float

    if safe_divide:
        with np.errstate(divide="ignore", invalid="ignore"):
            result = (nir_float - swir2_float) / denominator
        logger.debug(f"NBR computed with safe divide: {np.nanmean(result):.3f} mean")
    else:
        result = (nir_float - swir2_float) / denominator
        logger.debug(f"NBR computed: {np.nanmean(result):.3f} mean")

    return result


def ndwi(nir: np.ndarray, swir1: np.ndarray, safe_divide: bool = True) -> np.ndarray:
    """
    Compute Normalized Difference Water Index (NDWI).

    NDWI quantifies vegetation water content and moisture stress.
    Values range from -1 to 1:
    - NDWI > 0.4: High water content or dense vegetation
    - 0.1 < NDWI ≤ 0.4: Moderate moisture
    - NDWI ≤ 0.1: Low water (dry fuel, stressed vegetation)

    Formula: NDWI = (NIR - SWIR1) / (NIR + SWIR1)

    Args:
        nir: Near-infrared band (typically Sentinel-2 B8)
        swir1: Shortwave infrared band 1 (typically Sentinel-2 B11)
        safe_divide: If True, handle divide-by-zero by returning NaN

    Returns:
        NDWI array with same shape as input bands

    Raises:
        ValueError: If input arrays have different shapes

    Example:
        >>> nir = np.array([[[500, 600], [520, 510]]])
        >>> swir1 = np.array([[[300, 350], [320, 310]]])
        >>> ndwi_result = ndwi(nir, swir1)
        >>> ndwi_result.shape
        (1, 2, 2)
    """
    if nir.shape != swir1.shape:
        raise ValueError(
            f"Band shapes do not match: nir {nir.shape} vs swir1 {swir1.shape}"
        )

    logger.debug(f"Computing NDWI with shape {nir.shape}")

    nir_float = nir.astype(np.float32)
    swir1_float = swir1.astype(np.float32)

    denominator = nir_float + swir1_float

    if safe_divide:
        with np.errstate(divide="ignore", invalid="ignore"):
            result = (nir_float - swir1_float) / denominator
        logger.debug(f"NDWI computed with safe divide: {np.nanmean(result):.3f} mean")
    else:
        result = (nir_float - swir1_float) / denominator
        logger.debug(f"NDWI computed: {np.nanmean(result):.3f} mean")

    return result
