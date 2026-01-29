"""
License Plate Recognition System

A professional license plate detection and recognition system using YOLOv8.
"""

__version__ = "1.0.0"
__author__ = "Your Name"

from src.core.detector import LicensePlateDetector
from src.core.enhancer import LicensePlateEnhancer
from src.core.sorter import CharacterSorter

__all__ = [
    "LicensePlateDetector",
    "LicensePlateEnhancer",
    "CharacterSorter",
]
