"""
License Plate Tracker Module

Provides smooth tracking and visualization for license plate detection in video streams.
Reduces flickering and provides stable text display.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import time
from ..utils.ui_renderer import UIRenderer


@dataclass
class TrackedPlate:
    """Represents a tracked license plate."""

    id: int
    bbox: List[int]  # [x1, y1, x2, y2]
    confidence: float
    text: str
    text_confidence: float
    last_seen: float
    stable_text: str  # Most stable/frequent text
    text_history: List[str]  # History of detected texts
    bbox_history: List[List[int]]  # History of bounding boxes
    smoothed_bbox: List[float]  # Smoothed bounding box
    frames_since_text_update: int

    def __post_init__(self):
        if not hasattr(self, "text_history"):
            self.text_history = []
        if not hasattr(self, "bbox_history"):
            self.bbox_history = []
        if not hasattr(self, "smoothed_bbox"):
            self.smoothed_bbox = [float(x) for x in self.bbox]
        if not hasattr(self, "frames_since_text_update"):
            self.frames_since_text_update = 0


class PlateTracker:
    """
    Tracks license plates across video frames to provide smooth visualization
    and reduce flickering effects.
    """

    def __init__(
        self,
        max_disappeared: int = 30,
        max_distance: float = 100,
        bbox_smoothing_factor: float = 0.3,
        text_stability_threshold: int = 3,
        text_confidence_threshold: float = 0.5,
        min_text_length: int = 2,
    ):
        """
        Initialize PlateTracker.

        Args:
            max_disappeared: Maximum frames a plate can be missing before removal
            max_distance: Maximum distance for plate matching between frames
            bbox_smoothing_factor: Smoothing factor for bounding box (0-1, higher = more smoothing)
            text_stability_threshold: Minimum occurrences for text to be considered stable
            text_confidence_threshold: Minimum confidence for text to be accepted
            min_text_length: Minimum text length to be considered valid
        """
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.bbox_smoothing_factor = bbox_smoothing_factor
        self.text_stability_threshold = text_stability_threshold
        self.text_confidence_threshold = text_confidence_threshold
        self.min_text_length = min_text_length

        self.tracked_plates: Dict[int, TrackedPlate] = {}
        self.next_id = 0

        # Initialize UI renderer for professional visualization
        self.ui_renderer = UIRenderer()

    def update(
        self,
        detections: List[List],
        plate_texts: List[str] = None,
        text_confidences: List[float] = None,
    ) -> List[TrackedPlate]:
        """
        Update tracker with new detections.

        Args:
            detections: List of detections [[x1, y1, x2, y2, confidence], ...]
            plate_texts: List of detected texts for each plate
            text_confidences: List of text detection confidences

        Returns:
            List of tracked plates
        """
        current_time = time.time()

        if plate_texts is None:
            plate_texts = [""] * len(detections)
        if text_confidences is None:
            text_confidences = [0.0] * len(detections)

        # Match detections to existing tracked plates
        matched_plates = []
        unmatched_detections = list(range(len(detections)))

        if self.tracked_plates:
            # Calculate distances between current detections and tracked plates
            distances = self._calculate_distances(detections)

            # Assign detections to closest tracked plates
            for plate_id, tracked_plate in list(self.tracked_plates.items()):
                if not unmatched_detections:
                    break

                best_match_idx = None
                best_distance = float("inf")

                for det_idx in unmatched_detections:
                    if plate_id in distances and det_idx in distances[plate_id]:
                        distance = distances[plate_id][det_idx]
                        if distance < best_distance and distance < self.max_distance:
                            best_distance = distance
                            best_match_idx = det_idx

                if best_match_idx is not None:
                    # Update existing tracked plate
                    self._update_tracked_plate(
                        tracked_plate,
                        detections[best_match_idx],
                        plate_texts[best_match_idx],
                        text_confidences[best_match_idx],
                        current_time,
                    )
                    matched_plates.append(tracked_plate)
                    unmatched_detections.remove(best_match_idx)

        # Create new tracked plates for unmatched detections
        for det_idx in unmatched_detections:
            new_plate = self._create_tracked_plate(
                detections[det_idx],
                plate_texts[det_idx],
                text_confidences[det_idx],
                current_time,
            )
            self.tracked_plates[new_plate.id] = new_plate
            matched_plates.append(new_plate)

        # Remove plates that haven't been seen for too long
        self._remove_old_plates(current_time)

        return matched_plates

    def _calculate_distances(
        self, detections: List[List]
    ) -> Dict[int, Dict[int, float]]:
        """Calculate distances between detections and tracked plates."""
        distances = {}

        for plate_id, tracked_plate in self.tracked_plates.items():
            distances[plate_id] = {}
            tracked_center = self._get_bbox_center(tracked_plate.smoothed_bbox)

            for det_idx, detection in enumerate(detections):
                det_center = self._get_bbox_center(detection[:4])
                distance = np.sqrt(
                    (tracked_center[0] - det_center[0]) ** 2
                    + (tracked_center[1] - det_center[1]) ** 2
                )
                distances[plate_id][det_idx] = distance

        return distances

    def _get_bbox_center(self, bbox: List) -> Tuple[float, float]:
        """Get center point of bounding box."""
        return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)

    def _create_tracked_plate(
        self, detection: List, text: str, text_confidence: float, current_time: float
    ) -> TrackedPlate:
        """Create new tracked plate."""
        bbox = detection[:4]
        confidence = detection[4]

        tracked_plate = TrackedPlate(
            id=self.next_id,
            bbox=bbox,
            confidence=confidence,
            text=text,
            text_confidence=text_confidence,
            last_seen=current_time,
            stable_text="",
            text_history=[],
            bbox_history=[bbox],
            smoothed_bbox=[float(x) for x in bbox],
            frames_since_text_update=0,
        )

        # Add text to history if valid
        if self._is_valid_text(text, text_confidence):
            tracked_plate.text_history.append(text)
            tracked_plate.stable_text = self._get_most_frequent_text(
                tracked_plate.text_history
            )

        self.next_id += 1
        return tracked_plate

    def _update_tracked_plate(
        self,
        tracked_plate: TrackedPlate,
        detection: List,
        text: str,
        text_confidence: float,
        current_time: float,
    ) -> None:
        """Update existing tracked plate."""
        bbox = detection[:4]
        confidence = detection[4]

        # Update basic properties
        tracked_plate.bbox = bbox
        tracked_plate.confidence = confidence
        tracked_plate.last_seen = current_time
        tracked_plate.frames_since_text_update += 1

        # Smooth bounding box
        for i in range(4):
            tracked_plate.smoothed_bbox[i] = (
                self.bbox_smoothing_factor * tracked_plate.smoothed_bbox[i]
                + (1 - self.bbox_smoothing_factor) * bbox[i]
            )

        # Update bbox history (keep last 10)
        tracked_plate.bbox_history.append(bbox)
        if len(tracked_plate.bbox_history) > 10:
            tracked_plate.bbox_history.pop(0)

        # Update text if valid and different
        if self._is_valid_text(text, text_confidence):
            if (
                text != tracked_plate.text
                or tracked_plate.frames_since_text_update > 30
            ):
                tracked_plate.text = text
                tracked_plate.text_confidence = text_confidence
                tracked_plate.text_history.append(text)
                tracked_plate.frames_since_text_update = 0

                # Keep text history manageable (last 20 entries)
                if len(tracked_plate.text_history) > 20:
                    tracked_plate.text_history.pop(0)

                # Update stable text
                tracked_plate.stable_text = self._get_most_frequent_text(
                    tracked_plate.text_history
                )

    def _is_valid_text(self, text: str, confidence: float) -> bool:
        """Check if text is valid for tracking."""
        return (
            len(text.strip()) >= self.min_text_length
            and confidence >= self.text_confidence_threshold
        )

    def _get_most_frequent_text(self, text_history: List[str]) -> str:
        """Get most frequent text from history."""
        if not text_history:
            return ""

        # Count occurrences
        text_counts = {}
        for text in text_history:
            text_counts[text] = text_counts.get(text, 0) + 1

        # Find most frequent text that meets stability threshold
        for text, count in sorted(
            text_counts.items(), key=lambda x: x[1], reverse=True
        ):
            if count >= self.text_stability_threshold:
                return text

        # If no text meets threshold, return most frequent
        return max(text_counts.items(), key=lambda x: x[1])[0]

    def _remove_old_plates(self, current_time: float) -> None:
        """Remove plates that haven't been seen for too long."""
        to_remove = []
        for plate_id, tracked_plate in self.tracked_plates.items():
            if (
                current_time - tracked_plate.last_seen > self.max_disappeared / 30.0
            ):  # Assuming 30 FPS
                to_remove.append(plate_id)

        for plate_id in to_remove:
            del self.tracked_plates[plate_id]

    def get_display_info(
        self, tracked_plate: TrackedPlate
    ) -> Tuple[List[int], str, str]:
        """
        Get display information for a tracked plate.

        Returns:
            Tuple of (smoothed_bbox, display_text, status)
        """
        # Use smoothed bounding box
        bbox = [int(x) for x in tracked_plate.smoothed_bbox]

        # Use stable text if available, otherwise current text
        display_text = (
            tracked_plate.stable_text
            if tracked_plate.stable_text
            else tracked_plate.text
        )

        # Determine status based on text stability and confidence
        if (
            tracked_plate.stable_text
            and len(tracked_plate.text_history) >= self.text_stability_threshold
        ):
            status = "stable"  # Green for stable text
        elif (
            tracked_plate.text
            and tracked_plate.text_confidence > self.text_confidence_threshold
        ):
            status = "reading"  # Yellow for confident text
        else:
            status = "detected"  # Blue for detection only

        return bbox, display_text, status

    def draw_tracked_plates(
        self, img: np.ndarray, tracked_plates: List[TrackedPlate]
    ) -> None:
        """
        Draw all tracked plates with professional UI.

        Args:
            img: Image to draw on
            tracked_plates: List of tracked plates
        """
        for tracked_plate in tracked_plates:
            bbox, display_text, status = self.get_display_info(tracked_plate)

            self.ui_renderer.draw_plate_card(
                img=img,
                bbox=bbox,
                plate_id=tracked_plate.id,
                confidence=tracked_plate.confidence,
                text=display_text,
                status=status,
            )

    def reset(self) -> None:
        """Reset tracker state."""
        self.tracked_plates.clear()
        self.next_id = 0
