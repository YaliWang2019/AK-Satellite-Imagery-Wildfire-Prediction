"""
Feature extraction module for vegetation and burn indices.

Provides functions to compute normalized difference indices from satellite bands.
"""

from src.features.indices import ndvi, nbr, ndwi

__all__ = ["ndvi", "nbr", "ndwi"]
