"""Visualization utilities for license plate detection."""

import cv2
import numpy as np
from typing import Tuple, Optional


def draw_detection(
    image: np.ndarray,
    bbox: Tuple[int, int, int, int],
    label: str,
    confidence: float,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    """
    Draw bounding box and label on image.

    Args:
        image: Input image
        bbox: Bounding box (x1, y1, x2, y2)
        label: Text label
        confidence: Confidence score
        color: Box color (B, G, R)
        thickness: Line thickness

    Returns:
        Image with drawn detection
    """
    x1, y1, x2, y2 = bbox

    # Draw bounding box
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

    # Prepare label text
    text = f"{label}: {confidence:.2f}"

    # Get text size
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)

    # Draw label background
    cv2.rectangle(image, (x1, y1 - h - 10), (x1 + w, y1), color, -1)

    # Draw label text
    cv2.putText(image, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

    return image


def create_video_writer(
    output_path: str, fps: int, width: int, height: int, codec: str = "mp4v"
) -> cv2.VideoWriter:
    """
    Create video writer object.

    Args:
        output_path: Output video file path
        fps: Frames per second
        width: Frame width
        height: Frame height
        codec: Video codec fourcc code

    Returns:
        VideoWriter object
    """
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    return writer


def add_text_overlay(
    image: np.ndarray,
    text: str,
    position: Tuple[int, int] = (10, 30),
    font_scale: float = 0.7,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    """
    Add text overlay to image.

    Args:
        image: Input image
        text: Text to display
        position: Text position (x, y)
        font_scale: Font scale
        color: Text color (B, G, R)
        thickness: Text thickness

    Returns:
        Image with text overlay
    """
    cv2.putText(
        image, text, position, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness
    )

    return image
