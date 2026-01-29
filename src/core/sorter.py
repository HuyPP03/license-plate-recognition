"""
Character Sorter Module

This module provides functionality to sort detected characters based on their
position and size, with support for multi-line text recognition.
"""

import numpy as np
from typing import List, Dict, Any, Optional


class CharacterSorter:
    """
    Class to sort characters based on position and size.

    Supports multi-line character recognition with adaptive clustering.
    """

    def __init__(
        self,
        y_cluster_method: str = "adaptive",
        x_overlap_threshold: float = 0.5,
        min_char_height: int = 5,
        min_confidence: float = 0.15,
    ):
        """
        Initialize CharacterSorter.

        Args:
            y_cluster_method: Method for row clustering ('adaptive' recommended)
            x_overlap_threshold: Threshold for X-axis overlap detection
            min_char_height: Minimum character height in pixels
            min_confidence: Minimum confidence score for character detection
        """
        self.y_cluster_method = y_cluster_method
        self.x_overlap_threshold = x_overlap_threshold
        self.min_char_height = min_char_height
        self.min_confidence = min_confidence

    def calculate_iou(self, box1: Dict[str, float], box2: Dict[str, float]) -> float:
        """
        Calculate Intersection over Union (IoU) between two boxes.

        Args:
            box1: First bounding box with keys: x, y, width, height
            box2: Second bounding box with keys: x, y, width, height

        Returns:
            IoU value (0.0 to 1.0)
        """
        x1_min = box1["x"] - box1["width"] / 2
        y1_min = box1["y"] - box1["height"] / 2
        x1_max = box1["x"] + box1["width"] / 2
        y1_max = box1["y"] + box1["height"] / 2

        x2_min = box2["x"] - box2["width"] / 2
        y2_min = box2["y"] - box2["height"] / 2
        x2_max = box2["x"] + box2["width"] / 2
        y2_max = box2["y"] + box2["height"] / 2

        x_inter_min = max(x1_min, x2_min)
        y_inter_min = max(y1_min, y2_min)
        x_inter_max = min(x1_max, x2_max)
        y_inter_max = min(y1_max, y2_max)

        if x_inter_max < x_inter_min or y_inter_max < y_inter_min:
            return 0.0

        inter_area = (x_inter_max - x_inter_min) * (y_inter_max - y_inter_min)

        box1_area = box1["width"] * box1["height"]
        box2_area = box2["width"] * box2["height"]
        union_area = box1_area + box2_area - inter_area

        return inter_area / union_area if union_area > 0 else 0.0

    def calculate_y_overlap(
        self, box1: Dict[str, float], box2: Dict[str, float]
    ) -> float:
        """
        Calculate Y-axis overlap ratio between two boxes.

        Args:
            box1: First bounding box
            box2: Second bounding box

        Returns:
            Overlap ratio relative to minimum height
        """
        y1_min = box1["y"] - box1["height"] / 2
        y1_max = box1["y"] + box1["height"] / 2

        y2_min = box2["y"] - box2["height"] / 2
        y2_max = box2["y"] + box2["height"] / 2

        overlap = max(0, min(y1_max, y2_max) - max(y1_min, y2_min))
        min_height = min(box1["height"], box2["height"])

        return overlap / min_height if min_height > 0 else 0

    def is_duplicate(self, box1: Dict[str, float], box2: Dict[str, float]) -> bool:
        """
        Check if two boxes are duplicates.

        Args:
            box1: First bounding box
            box2: Second bounding box

        Returns:
            True if boxes are duplicates, False otherwise
        """
        iou = self.calculate_iou(box1, box2)
        if iou > 0.6:
            return True

        x_distance = abs(box1["x"] - box2["x"])
        y_distance = abs(box1["y"] - box2["y"])

        if x_distance < 5 and y_distance < 5:
            return True

        return False

    def remove_duplicates(self, chars: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Remove duplicate character detections.

        Args:
            chars: List of character detections

        Returns:
            List of characters with duplicates removed
        """
        if len(chars) <= 1:
            return chars

        # Sort by confidence (highest first)
        chars_sorted = sorted(chars, key=lambda c: c["confidence"], reverse=True)

        keep = []
        for char in chars_sorted:
            is_dup = False
            for kept_char in keep:
                if self.is_duplicate(char, kept_char):
                    is_dup = True
                    break

            if not is_dup:
                keep.append(char)

        return keep

    def are_same_row_by_overlap(
        self, char1: Dict[str, float], char2: Dict[str, float], threshold: float = 0.3
    ) -> bool:
        """
        Check if two characters are in the same row based on Y overlap.

        Args:
            char1: First character
            char2: Second character
            threshold: Minimum overlap ratio to consider same row

        Returns:
            True if characters are in the same row
        """
        y_overlap = self.calculate_y_overlap(char1, char2)
        return y_overlap >= threshold

    def cluster_by_rows_adaptive(
        self, chars: List[Dict[str, Any]], debug: bool = False
    ) -> List[List[Dict[str, Any]]]:
        """
        Group characters into rows using adaptive method.

        Args:
            chars: List of character detections
            debug: Enable debug output

        Returns:
            List of rows, where each row is a list of characters
        """
        if not chars:
            return []

        if len(chars) == 1:
            return [chars]

        # Sort by Y coordinate
        chars_sorted = sorted(chars, key=lambda c: c["y"])

        rows = []
        current_row = [chars_sorted[0]]

        for i in range(1, len(chars_sorted)):
            char = chars_sorted[i]

            # Check if character belongs to current row
            is_same_row = False
            for row_char in current_row:
                if self.are_same_row_by_overlap(char, row_char, threshold=0.3):
                    is_same_row = True
                    break

            if is_same_row:
                current_row.append(char)
            else:
                rows.append(current_row)
                current_row = [char]

        if current_row:
            rows.append(current_row)

        if debug:
            print(f"\n🔍 Row clustering details:")
            for i, row in enumerate(rows):
                y_values = [c["y"] for c in row]
                h_values = [c["height"] for c in row]
                print(
                    f"  Row {i+1}: y_range=[{min(y_values):.1f}, {max(y_values):.1f}], "
                    f"avg_h={np.mean(h_values):.1f}, chars={len(row)}"
                )

        return rows

    def sort_row_by_x(self, row: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Sort characters in a row by X coordinate.

        Args:
            row: List of characters in a row

        Returns:
            Sorted list of characters
        """
        return sorted(row, key=lambda c: c["x"])

    def sort_characters(
        self, predictions: List[Dict[str, Any]], debug: bool = False
    ) -> str:
        """
        Main function: Sort characters from predictions and return text.

        Args:
            predictions: List of character predictions with bbox and confidence
            debug: Enable debug output

        Returns:
            Recognized text string
        """
        if not predictions:
            return ""

        # Filter characters by height and confidence
        chars = []
        for pred in predictions:
            if pred.get("height", 0) < self.min_char_height:
                if debug:
                    print(
                        f"  ⚠️ Skipped '{pred['class']}': "
                        f"height too small ({pred.get('height', 0)})"
                    )
                continue

            if pred.get("confidence", 0) < self.min_confidence:
                if debug:
                    print(
                        f"  ⚠️ Skipped '{pred['class']}': "
                        f"confidence too low ({pred.get('confidence', 0):.3f})"
                    )
                continue

            chars.append(
                {
                    "char": pred["class"],
                    "x": pred["x"],
                    "y": pred["y"],
                    "width": pred["width"],
                    "height": pred["height"],
                    "confidence": pred["confidence"],
                }
            )

        if not chars:
            return ""

        if debug:
            print(f"\n🔍 Characters after filtering:")
            for c in sorted(chars, key=lambda x: x["x"]):
                print(
                    f"  '{c['char']}': x={c['x']:.1f}, y={c['y']:.1f}, "
                    f"w={c['width']:.1f}, h={c['height']:.1f}, conf={c['confidence']:.3f}"
                )

        # Remove duplicates
        chars_before = len(chars)
        chars = self.remove_duplicates(chars)
        chars_after = len(chars)

        if debug and chars_before != chars_after:
            print(f"\n  Removed {chars_before - chars_after} duplicates")

        # Cluster into rows
        rows = self.cluster_by_rows_adaptive(chars, debug)

        # Sort each row by X coordinate
        sorted_rows = []
        for row in rows:
            sorted_row = self.sort_row_by_x(row)
            sorted_rows.append(sorted_row)

        if debug:
            print(f"\n� Final Result:")
            print(f"Total chars: {len(chars)}")
            print(f"Number of rows: {len(sorted_rows)}")
            for i, row in enumerate(sorted_rows):
                text = "".join([c["char"] for c in row])
                y_values = [c["y"] for c in row]
                avg_y = np.mean(y_values)
                avg_conf = np.mean([c["confidence"] for c in row])
                print(
                    f"  Row {i+1} (y={avg_y:.1f}, "
                    f"y_range=[{min(y_values):.1f}-{max(y_values):.1f}], "
                    f"conf={avg_conf:.2f}): {text}"
                )

        # Combine rows into final text
        texts = []
        for row in sorted_rows:
            row_text = "".join([c["char"] for c in row])
            if row_text:
                texts.append(row_text)

        # Return single line or multi-line text
        if len(texts) == 1:
            return texts[0]
        else:
            return "".join(texts)
