"""
UI Renderer Module

Provides professional and beautiful UI rendering for license plate detection results.
Includes modern design elements, gradients, shadows, and clean typography.
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
import math


class UIRenderer:
    """
    Professional UI renderer for license plate detection visualization.

    Features:
    - Modern card-based design
    - Gradient backgrounds
    - Drop shadows
    - Professional typography
    - Color-coded status indicators
    - Animated elements
    """

    def __init__(
        self,
        primary_color: Tuple[int, int, int] = (41, 128, 185),  # Modern blue
        success_color: Tuple[int, int, int] = (39, 174, 96),  # Green
        warning_color: Tuple[int, int, int] = (241, 196, 15),  # Yellow
        danger_color: Tuple[int, int, int] = (231, 76, 60),  # Red
        background_alpha: float = 0.85,
        shadow_alpha: float = 0.3,
    ):
        """
        Initialize UI Renderer.

        Args:
            primary_color: Primary brand color (BGR)
            success_color: Success state color (BGR)
            warning_color: Warning state color (BGR)
            danger_color: Danger state color (BGR)
            background_alpha: Background transparency
            shadow_alpha: Shadow transparency
        """
        self.primary_color = primary_color
        self.success_color = success_color
        self.warning_color = warning_color
        self.danger_color = danger_color
        self.background_alpha = background_alpha
        self.shadow_alpha = shadow_alpha

        # Typography settings
        self.font_face = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale_large = 0.8
        self.font_scale_medium = 0.6
        self.font_scale_small = 0.5
        self.font_thickness = 2

        # UI constants
        self.padding = 15
        self.margin = 10
        self.border_radius = 8
        self.shadow_offset = 3

    def create_gradient_background(
        self,
        width: int,
        height: int,
        color1: Tuple[int, int, int],
        color2: Tuple[int, int, int],
        direction: str = "vertical",
    ) -> np.ndarray:
        """Create gradient background."""
        gradient = np.zeros((height, width, 3), dtype=np.uint8)

        if direction == "vertical":
            for y in range(height):
                ratio = y / height
                blended_color = [
                    int(color1[i] * (1 - ratio) + color2[i] * ratio) for i in range(3)
                ]
                gradient[y, :] = blended_color
        else:  # horizontal
            for x in range(width):
                ratio = x / width
                blended_color = [
                    int(color1[i] * (1 - ratio) + color2[i] * ratio) for i in range(3)
                ]
                gradient[:, x] = blended_color

        return gradient

    def draw_rounded_rectangle(
        self,
        img: np.ndarray,
        pt1: Tuple[int, int],
        pt2: Tuple[int, int],
        color: Tuple[int, int, int],
        thickness: int = -1,
        radius: int = None,
    ) -> None:
        """Draw rounded rectangle."""
        if radius is None:
            radius = self.border_radius

        x1, y1 = pt1
        x2, y2 = pt2

        # Draw main rectangles
        cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
        cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, thickness)

        # Draw corner circles
        cv2.circle(img, (x1 + radius, y1 + radius), radius, color, thickness)
        cv2.circle(img, (x2 - radius, y1 + radius), radius, color, thickness)
        cv2.circle(img, (x1 + radius, y2 - radius), radius, color, thickness)
        cv2.circle(img, (x2 - radius, y2 - radius), radius, color, thickness)

    def draw_shadow(
        self,
        img: np.ndarray,
        pt1: Tuple[int, int],
        pt2: Tuple[int, int],
        radius: int = None,
    ) -> None:
        """Draw drop shadow."""
        if radius is None:
            radius = self.border_radius

        x1, y1 = pt1
        x2, y2 = pt2

        # Create shadow overlay
        shadow_overlay = img.copy()
        shadow_color = (0, 0, 0)  # Black shadow

        # Draw shadow slightly offset
        shadow_x1 = x1 + self.shadow_offset
        shadow_y1 = y1 + self.shadow_offset
        shadow_x2 = x2 + self.shadow_offset
        shadow_y2 = y2 + self.shadow_offset

        self.draw_rounded_rectangle(
            shadow_overlay,
            (shadow_x1, shadow_y1),
            (shadow_x2, shadow_y2),
            shadow_color,
            -1,
            radius,
        )

        # Blend shadow with original image
        cv2.addWeighted(
            img, 1 - self.shadow_alpha, shadow_overlay, self.shadow_alpha, 0, img
        )

    def draw_plate_card(
        self,
        img: np.ndarray,
        bbox: List[int],
        plate_id: int,
        confidence: float,
        text: str,
        status: str = "detected",  # "detected", "reading", "stable"
    ) -> None:
        """
        Draw modern card-style plate detection.

        Args:
            img: Image to draw on
            bbox: Bounding box [x1, y1, x2, y2]
            plate_id: Plate ID
            confidence: Detection confidence
            text: Detected text
            status: Detection status
        """
        x1, y1, x2, y2 = bbox

        # Determine colors based on status
        if status == "stable" and text:
            border_color = self.success_color
            bg_color = tuple(int(c * 0.2) for c in self.success_color)
            status_icon = "✓"
        elif status == "reading" and text:
            border_color = self.warning_color
            bg_color = tuple(int(c * 0.2) for c in self.warning_color)
            status_icon = "⟳"
        else:
            border_color = self.primary_color
            bg_color = tuple(int(c * 0.2) for c in self.primary_color)
            status_icon = "◯"

        # Draw main bounding box with modern style
        thickness = 3 if text else 2

        # Draw corner accents (modern style)
        corner_length = 20
        corner_thickness = 4

        # Top-left corner
        cv2.line(
            img, (x1, y1), (x1 + corner_length, y1), border_color, corner_thickness
        )
        cv2.line(
            img, (x1, y1), (x1, y1 + corner_length), border_color, corner_thickness
        )

        # Top-right corner
        cv2.line(
            img, (x2, y1), (x2 - corner_length, y1), border_color, corner_thickness
        )
        cv2.line(
            img, (x2, y1), (x2, y1 + corner_length), border_color, corner_thickness
        )

        # Bottom-left corner
        cv2.line(
            img, (x1, y2), (x1 + corner_length, y2), border_color, corner_thickness
        )
        cv2.line(
            img, (x1, y2), (x1, y2 - corner_length), border_color, corner_thickness
        )

        # Bottom-right corner
        cv2.line(
            img, (x2, y2), (x2 - corner_length, y2), border_color, corner_thickness
        )
        cv2.line(
            img, (x2, y2), (x2, y2 - corner_length), border_color, corner_thickness
        )

        # Create info card
        card_height = 80 if text else 60
        card_width = max(200, len(text) * 12 + 100) if text else 150

        # Position card above or below bbox
        if y1 > card_height + 20:
            card_y1 = y1 - card_height - 10
            card_y2 = y1 - 10
        else:
            card_y1 = y2 + 10
            card_y2 = y2 + card_height + 10

        card_x1 = max(10, x1)
        card_x2 = min(img.shape[1] - 10, card_x1 + card_width)

        # Draw shadow first
        self.draw_shadow(img, (card_x1, card_y1), (card_x2, card_y2))

        # Create card background with gradient
        card_bg = self.create_gradient_background(
            card_x2 - card_x1,
            card_y2 - card_y1,
            (45, 45, 45),  # Dark gray
            (25, 25, 25),  # Darker gray
            "vertical",
        )

        # Apply card background
        card_overlay = img.copy()
        card_overlay[card_y1:card_y2, card_x1:card_x2] = card_bg
        cv2.addWeighted(
            img, 1 - self.background_alpha, card_overlay, self.background_alpha, 0, img
        )

        # Draw card border
        self.draw_rounded_rectangle(
            img, (card_x1, card_y1), (card_x2, card_y2), border_color, 2
        )

        # Draw card content
        text_y = card_y1 + 25

        # Status icon and ID
        header_text = f"{status_icon} ID: {plate_id:03d}"
        cv2.putText(
            img,
            header_text,
            (card_x1 + self.padding, text_y),
            self.font_face,
            self.font_scale_medium,
            (255, 255, 255),
            self.font_thickness,
        )

        # Confidence bar
        conf_y = text_y + 25
        bar_width = card_width - 2 * self.padding
        bar_height = 6
        bar_x1 = card_x1 + self.padding
        bar_x2 = bar_x1 + bar_width

        # Background bar
        cv2.rectangle(
            img, (bar_x1, conf_y), (bar_x2, conf_y + bar_height), (60, 60, 60), -1
        )

        # Confidence fill
        fill_width = int(bar_width * confidence)
        if confidence > 0.8:
            conf_color = self.success_color
        elif confidence > 0.5:
            conf_color = self.warning_color
        else:
            conf_color = self.danger_color

        cv2.rectangle(
            img,
            (bar_x1, conf_y),
            (bar_x1 + fill_width, conf_y + bar_height),
            conf_color,
            -1,
        )

        # Confidence text
        conf_text = f"{confidence:.1%}"
        cv2.putText(
            img,
            conf_text,
            (bar_x2 - 50, conf_y - 5),
            self.font_face,
            self.font_scale_small,
            (200, 200, 200),
            1,
        )

        # License plate text
        if text:
            text_y_pos = conf_y + 30
            # Draw text background
            text_bg_color = tuple(int(c * 0.8) for c in border_color)
            text_size = cv2.getTextSize(
                text, self.font_face, self.font_scale_large, self.font_thickness
            )[0]
            text_bg_x1 = card_x1 + self.padding
            text_bg_x2 = text_bg_x1 + text_size[0] + 10
            text_bg_y1 = text_y_pos - text_size[1] - 5
            text_bg_y2 = text_y_pos + 5

            self.draw_rounded_rectangle(
                img,
                (text_bg_x1, text_bg_y1),
                (text_bg_x2, text_bg_y2),
                text_bg_color,
                -1,
                4,
            )

            cv2.putText(
                img,
                text,
                (text_bg_x1 + 5, text_y_pos),
                self.font_face,
                self.font_scale_large,
                (255, 255, 255),
                self.font_thickness,
            )

    def draw_stats_panel(
        self,
        img: np.ndarray,
        stats: Dict[str, any],
        position: str = "top-left",  # "top-left", "top-right", "bottom-left", "bottom-right"
    ) -> None:
        """
        Draw professional stats panel.

        Args:
            img: Image to draw on
            stats: Statistics dictionary
            position: Panel position
        """
        panel_width = 300
        panel_height = 120

        # Calculate position
        if position == "top-left":
            panel_x1, panel_y1 = 20, 20
        elif position == "top-right":
            panel_x1, panel_y1 = img.shape[1] - panel_width - 20, 20
        elif position == "bottom-left":
            panel_x1, panel_y1 = 20, img.shape[0] - panel_height - 20
        else:  # bottom-right
            panel_x1, panel_y1 = (
                img.shape[1] - panel_width - 20,
                img.shape[0] - panel_height - 20,
            )

        panel_x2 = panel_x1 + panel_width
        panel_y2 = panel_y1 + panel_height

        # Draw shadow
        self.draw_shadow(img, (panel_x1, panel_y1), (panel_x2, panel_y2))

        # Create panel background
        panel_bg = self.create_gradient_background(
            panel_width,
            panel_height,
            (40, 40, 40),  # Dark
            (20, 20, 20),  # Darker
            "diagonal",
        )

        # Apply background
        panel_overlay = img.copy()
        panel_overlay[panel_y1:panel_y2, panel_x1:panel_x2] = panel_bg
        cv2.addWeighted(
            img, 1 - self.background_alpha, panel_overlay, self.background_alpha, 0, img
        )

        # Draw border
        self.draw_rounded_rectangle(
            img, (panel_x1, panel_y1), (panel_x2, panel_y2), self.primary_color, 2
        )

        # Draw stats content
        y_offset = panel_y1 + 25
        line_height = 22

        for key, value in stats.items():
            # Format key-value pair
            if isinstance(value, float):
                if key.lower() == "fps":
                    display_text = f"{key}: {value:.1f}"
                else:
                    display_text = f"{key}: {value:.2f}"
            else:
                display_text = f"{key}: {value}"

            # Choose color based on key
            if key.lower() in ["active", "tracked", "stable"]:
                text_color = self.success_color
            elif key.lower() in ["detected", "processing"]:
                text_color = self.warning_color
            else:
                text_color = (255, 255, 255)

            cv2.putText(
                img,
                display_text,
                (panel_x1 + self.padding, y_offset),
                self.font_face,
                self.font_scale_medium,
                text_color,
                self.font_thickness,
            )
            y_offset += line_height

    def draw_status_indicator(
        self,
        img: np.ndarray,
        status: str,
        message: str = "",
        position: Tuple[int, int] = None,
    ) -> None:
        """Draw animated status indicator."""
        if position is None:
            position = (img.shape[1] // 2, 50)

        x, y = position

        # Status colors and icons
        status_config = {
            "processing": (self.warning_color, "⟳", "PROCESSING"),
            "ready": (self.success_color, "✓", "READY"),
            "error": (self.danger_color, "⚠", "ERROR"),
            "loading": (self.primary_color, "◯", "LOADING"),
        }

        color, icon, default_msg = status_config.get(
            status, (self.primary_color, "◯", "UNKNOWN")
        )
        display_msg = message or default_msg

        # Create status badge
        badge_text = f"{icon} {display_msg}"
        text_size = cv2.getTextSize(
            badge_text, self.font_face, self.font_scale_medium, self.font_thickness
        )[0]

        badge_width = text_size[0] + 30
        badge_height = 40
        badge_x1 = x - badge_width // 2
        badge_y1 = y - badge_height // 2
        badge_x2 = badge_x1 + badge_width
        badge_y2 = badge_y1 + badge_height

        # Draw shadow
        self.draw_shadow(img, (badge_x1, badge_y1), (badge_x2, badge_y2))

        # Draw badge background
        badge_overlay = img.copy()
        self.draw_rounded_rectangle(
            badge_overlay, (badge_x1, badge_y1), (badge_x2, badge_y2), color, -1
        )
        cv2.addWeighted(
            img, 1 - self.background_alpha, badge_overlay, self.background_alpha, 0, img
        )

        # Draw badge border
        self.draw_rounded_rectangle(
            img, (badge_x1, badge_y1), (badge_x2, badge_y2), color, 2
        )

        # Draw text
        text_x = badge_x1 + 15
        text_y = badge_y1 + 25
        cv2.putText(
            img,
            badge_text,
            (text_x, text_y),
            self.font_face,
            self.font_scale_medium,
            (255, 255, 255),
            self.font_thickness,
        )
