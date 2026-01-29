"""Configuration management for license plate recognition."""

from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path


@dataclass
class DetectionConfig:
    """Configuration for license plate detection."""

    # Model paths
    plate_model_path: str = "src/models/best.pt"
    char_model_path: str = "src/models/char_best.pt"

    # Detection settings
    plate_confidence: float = 0.25
    char_confidence: float = 0.15
    use_char_detection: bool = True

    # Enhancement settings
    use_enhancement: bool = True
    enhancement_method: str = "lanczos"  # 'lanczos', 'bicubic', 'linear', 'area'
    target_height: int = 64
    min_scale: float = 1.0
    max_scale: float = 16.0

    # Character sorting settings
    y_cluster_method: str = "adaptive"
    x_overlap_threshold: float = 0.5
    min_char_height: int = 5
    min_char_confidence: float = 0.15

    # Video processing settings
    char_detect_interval: int = 10  # Detect characters every N frames
    show_video: bool = True
    save_video: bool = False

    def validate(self) -> bool:
        """
        Validate configuration parameters.

        Returns:
            True if valid, raises ValueError otherwise
        """
        if not Path(self.plate_model_path).exists():
            raise ValueError(f"Plate model not found: {self.plate_model_path}")

        if self.use_char_detection and not Path(self.char_model_path).exists():
            raise ValueError(f"Character model not found: {self.char_model_path}")

        if not 0 <= self.plate_confidence <= 1:
            raise ValueError("plate_confidence must be between 0 and 1")

        if not 0 <= self.char_confidence <= 1:
            raise ValueError("char_confidence must be between 0 and 1")

        if self.enhancement_method not in ["lanczos", "bicubic", "linear", "area"]:
            raise ValueError(f"Invalid enhancement_method: {self.enhancement_method}")

        if self.target_height <= 0:
            raise ValueError("target_height must be positive")

        if self.min_scale <= 0 or self.max_scale <= 0:
            raise ValueError("Scale factors must be positive")

        if self.min_scale > self.max_scale:
            raise ValueError("min_scale cannot be greater than max_scale")

        return True

    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {
            "plate_model_path": self.plate_model_path,
            "char_model_path": self.char_model_path,
            "plate_confidence": self.plate_confidence,
            "char_confidence": self.char_confidence,
            "use_char_detection": self.use_char_detection,
            "use_enhancement": self.use_enhancement,
            "enhancement_method": self.enhancement_method,
            "target_height": self.target_height,
            "min_scale": self.min_scale,
            "max_scale": self.max_scale,
            "y_cluster_method": self.y_cluster_method,
            "x_overlap_threshold": self.x_overlap_threshold,
            "min_char_height": self.min_char_height,
            "min_char_confidence": self.min_char_confidence,
            "char_detect_interval": self.char_detect_interval,
            "show_video": self.show_video,
            "save_video": self.save_video,
        }

    @classmethod
    def from_dict(cls, config_dict: dict) -> "DetectionConfig":
        """Create config from dictionary."""
        return cls(**config_dict)


@dataclass
class ModelConfig:
    """Configuration for YOLO models."""

    # Plate detection model
    plate_model_path: str = "src/models/best.pt"
    plate_img_size: int = 640
    plate_conf_threshold: float = 0.25
    plate_iou_threshold: float = 0.45

    # Character detection model
    char_model_path: str = "src/models/char_best.pt"
    char_img_size: int = 640
    char_conf_threshold: float = 0.15
    char_iou_threshold: float = 0.45

    # Device settings
    device: str = "cuda"  # 'cuda' or 'cpu'
    half_precision: bool = False  # Use FP16 for faster inference


# Default configuration
DEFAULT_CONFIG = DetectionConfig()
