"""
License Plate Detector Module

Main module for license plate detection and character recognition using YOLOv8.
"""

import cv2
import numpy as np
import os
from typing import List, Tuple, Optional, Union
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError(
        "ultralytics package is required. Install it with: pip install ultralytics"
    )

from .enhancer import LicensePlateEnhancer
from .sorter import CharacterSorter
from .tracker import PlateTracker


class LicensePlateDetector:
    """
    Main class for license plate detection and character recognition.

    Combines YOLO-based detection with image enhancement and character sorting
    for accurate license plate reading.
    """

    def __init__(
        self,
        plate_model_path: str = "best.pt",
        char_model_path: str = "char_best.pt",
        use_char_detection: bool = True,
        use_enhancement: bool = True,
        enhancement_method: str = "lanczos",
        target_height: int = 64,
    ):
        """
        Initialize LicensePlateDetector.

        Args:
            plate_model_path: Path to plate detection YOLO model
            char_model_path: Path to character detection YOLO model
            use_char_detection: Enable character recognition
            use_enhancement: Enable image enhancement
            enhancement_method: Enhancement interpolation method
            target_height: Target height for image enhancement
        """
        print(f"📥 Loading plate detection model: {plate_model_path}")

        if not os.path.exists(plate_model_path):
            raise FileNotFoundError(f"Plate model not found: {plate_model_path}")

        self.plate_model = YOLO(plate_model_path)

        self.use_char_detection = use_char_detection
        self.char_model = None
        self.char_sorter = None

        # Initialize character detection
        if self.use_char_detection:
            if os.path.exists(char_model_path):
                print(f"📥 Loading character detection model: {char_model_path}")
                self.char_model = YOLO(char_model_path)
                print("✅ Character detection model initialized")

                # Initialize character sorter
                self.char_sorter = CharacterSorter(
                    y_cluster_method="adaptive",
                    x_overlap_threshold=0.5,
                    min_char_height=5,
                    min_confidence=0.15,
                )
            else:
                print(f"⚠️ Character model not found: {char_model_path}")
                print("   Will only detect plates, not read characters")
                self.use_char_detection = False

        # Initialize image enhancer
        self.use_enhancement = use_enhancement
        if use_enhancement:
            print("📥 Loading image enhancer...")
            self.enhancer = LicensePlateEnhancer(
                upscale_method=enhancement_method,
                target_height=target_height,
                min_scale=1.0,
                max_scale=16.0,
            )
            print("✅ Image enhancer initialized")

        # Initialize plate tracker for smooth video processing
        self.tracker = PlateTracker(
            max_disappeared=30,
            max_distance=100,
            bbox_smoothing_factor=0.3,
            text_stability_threshold=3,
            text_confidence_threshold=0.5,
            min_text_length=2,
        )

    def detect_plates(
        self, image: np.ndarray, conf_threshold: float = 0.25
    ) -> List[List[Union[int, float]]]:
        """
        Detect license plates in an image.

        Args:
            image: Input image (BGR format)
            conf_threshold: Confidence threshold for detection

        Returns:
            List of detections [[x1, y1, x2, y2, confidence], ...]
        """
        results = self.plate_model(image, conf=conf_threshold, verbose=False)
        detections = []

        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                detections.append([int(x1), int(y1), int(x2), int(y2), float(conf)])

        return detections

    def detect_characters(
        self,
        plate_image: np.ndarray,
        conf_threshold: float = 0.25,
        visualize: bool = False,
        debug: bool = False,
    ) -> str:
        """
        Detect and recognize characters in a license plate image.

        Args:
            plate_image: License plate image (BGR format)
            conf_threshold: Confidence threshold for detection
            visualize: Show detection visualization
            debug: Enable debug output

        Returns:
            Recognized plate text
        """
        if not self.use_char_detection or self.char_model is None:
            return ""

        try:
            # Apply enhancement
            scale_factor = 1.0
            if self.use_enhancement:
                if debug:
                    print(f"\n🔧 Enhancing plate image...")
                    print(f"   Original size: {plate_image.shape}")

                plate_image_enhanced, scale_factor = self.enhancer.enhance(
                    plate_image,
                    denoise=False,
                    sharpen=True,
                    contrast=False,
                    binarize=False,
                    debug=debug,
                )

                if debug:
                    print(f"   Enhanced size: {plate_image_enhanced.shape}")
                    print(f"   Scale factor: {scale_factor:.2f}x")
            else:
                plate_image_enhanced = plate_image

            # Detect characters on enhanced image
            results = self.char_model(
                plate_image_enhanced, conf=conf_threshold, verbose=False
            )

            vis_image = plate_image_enhanced.copy() if visualize else None

            predictions = []
            for result in results:
                boxes = result.boxes

                for idx, box in enumerate(boxes):
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())

                    char = result.names[cls]

                    # Scale back to original coordinates
                    x1, y1, x2, y2 = (
                        x1 / scale_factor,
                        y1 / scale_factor,
                        x2 / scale_factor,
                        y2 / scale_factor,
                    )

                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    width = x2 - x1
                    height = y2 - y1

                    predictions.append(
                        {
                            "class": char,
                            "x": float(center_x),
                            "y": float(center_y),
                            "width": float(width),
                            "height": float(height),
                            "confidence": float(conf),
                            "bbox": [int(x1), int(y1), int(x2), int(y2)],
                        }
                    )

                    # Draw bounding boxes on enhanced image
                    if visualize:
                        self._draw_character_detection(
                            vis_image,
                            x1,
                            y1,
                            x2,
                            y2,
                            center_x,
                            center_y,
                            char,
                            conf,
                            idx,
                            scale_factor,
                        )

            # Sort and combine characters into text
            plate_text = self.char_sorter.sort_characters(predictions, debug=debug)

            # Display visualization if enabled
            if visualize and vis_image is not None:
                self._show_visualization(
                    vis_image, len(predictions), plate_text, scale_factor
                )

            return plate_text

        except Exception as e:
            print(f"⚠️ Character detection error: {e}")
            import traceback

            traceback.print_exc()
            return ""

    def _draw_character_detection(
        self,
        image: np.ndarray,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        center_x: float,
        center_y: float,
        char: str,
        conf: float,
        idx: int,
        scale_factor: float,
    ) -> None:
        """Draw character detection on visualization image."""
        x1_vis = int(x1 * scale_factor)
        y1_vis = int(y1 * scale_factor)
        x2_vis = int(x2 * scale_factor)
        y2_vis = int(y2 * scale_factor)

        # Color based on confidence
        if conf > 0.8:
            color = (0, 255, 0)
        elif conf > 0.6:
            color = (0, 255, 128)
        elif conf > 0.4:
            color = (0, 255, 255)
        else:
            color = (0, 128, 255)

        thickness = 3 if conf > 0.7 else 2
        cv2.rectangle(image, (x1_vis, y1_vis), (x2_vis, y2_vis), color, thickness)

        # Draw character label
        label = f"{char}"
        conf_label = f"{conf:.2f}"

        font_scale = 0.6
        (w, h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2
        )
        cv2.rectangle(
            image, (x1_vis, y1_vis - h - 10), (x1_vis + w + 5, y1_vis), color, -1
        )

        cv2.putText(
            image,
            label,
            (x1_vis + 2, y1_vis - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            2,
        )

        # Draw confidence score
        (w2, h2), _ = cv2.getTextSize(conf_label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.rectangle(
            image,
            (x2_vis - w2 - 5, y2_vis),
            (x2_vis, y2_vis + h2 + 5),
            (255, 255, 255),
            -1,
        )
        cv2.putText(
            image,
            conf_label,
            (x2_vis - w2 - 3, y2_vis + h2 + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
        )

        # Draw center point
        center_x_vis = int(center_x * scale_factor)
        center_y_vis = int(center_y * scale_factor)
        cv2.circle(image, (center_x_vis, center_y_vis), 4, (255, 0, 0), -1)
        cv2.putText(
            image,
            str(idx + 1),
            (center_x_vis + 5, center_y_vis - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 0, 0),
            1,
        )

    def _show_visualization(
        self, image: np.ndarray, num_chars: int, plate_text: str, scale_factor: float
    ) -> None:
        """Show visualization with header information."""
        header_height = 40
        header = np.zeros((header_height, image.shape[1], 3), dtype=np.uint8)
        header[:] = (50, 50, 50)

        info_text = (
            f"Detected: {num_chars} chars | "
            f"Result: {plate_text} | "
            f"Scale: {scale_factor:.2f}x"
        )
        cv2.putText(
            header,
            info_text,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
        )

        vis_image = np.vstack([header, image])
        cv2.imshow("Character Detection", vis_image)
        cv2.waitKey(0)

    def read_plate_text(
        self,
        plate_image: np.ndarray,
        conf_threshold: float = 0.25,
        visualize: bool = False,
        debug: bool = False,
    ) -> str:
        """
        Read text from a license plate image.

        Args:
            plate_image: License plate image
            conf_threshold: Confidence threshold
            visualize: Show visualization
            debug: Enable debug output

        Returns:
            Recognized plate text
        """
        if visualize and not debug:
            print("📷 Original plate image:")
            cv2.imshow("Plate Image", plate_image)
            cv2.waitKey(1000)
            print()

        return self.detect_characters(plate_image, conf_threshold, visualize, debug)

    def process_image(
        self,
        image_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        plate_conf: float = 0.25,
        char_conf: float = 0.25,
        visualize: bool = False,
        debug: bool = False,
    ) -> Tuple[Optional[np.ndarray], List[str]]:
        """
        Process a single image for license plate detection and recognition.

        Args:
            image_path: Path to input image
            output_path: Path to save output image (optional)
            plate_conf: Confidence threshold for plate detection
            char_conf: Confidence threshold for character detection
            visualize: Show character detection details
            debug: Enable debug output

        Returns:
            Tuple of (annotated_image, list_of_plate_texts)
        """
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"❌ Cannot read image: {image_path}")
            return None, []

        detections = self.detect_plates(image, plate_conf)
        plate_texts = []

        print(f"Found {len(detections)} license plate(s)")

        for i, (x1, y1, x2, y2, conf) in enumerate(detections):
            print(f"Processing Plate {i+1}/{len(detections)} (conf: {conf:.3f})...")

            plate_img = image[y1:y2, x1:x2]

            plate_text = ""
            if self.use_char_detection:
                plate_text = self.read_plate_text(
                    plate_img, char_conf, visualize=visualize, debug=debug
                )

            plate_texts.append(plate_text)

            # Draw professional plate card
            status = "stable" if plate_text else "detected"
            self.tracker.ui_renderer.draw_plate_card(
                img=image,
                bbox=[x1, y1, x2, y2],
                plate_id=i + 1,
                confidence=conf,
                text=plate_text,
                status=status,
            )

        # Add professional summary panel
        stats = {
            "Detected": len(detections),
            "Recognized": len([t for t in plate_texts if t]),
            "Status": "Complete",
        }
        self.tracker.ui_renderer.draw_stats_panel(image, stats, "top-left")

        # Save output
        if output_path:
            cv2.imwrite(str(output_path), image)
            print(f"💾 Saved to: {output_path}")

        # Display result
        cv2.imshow("Result", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        return image, plate_texts

    def process_video(
        self,
        video_source: Union[int, str, Path],
        output_path: Optional[Union[str, Path]] = None,
        plate_conf: float = 0.25,
        char_conf: float = 0.25,
        show: bool = True,
        char_detect_interval: int = 10,
        realtime_mode: bool = None,
    ) -> None:
        """
        Process video for license plate detection and recognition.

        Args:
            video_source: Video file path or camera index (0 for webcam)
            output_path: Path to save output video (optional)
            plate_conf: Confidence threshold for plate detection
            char_conf: Confidence threshold for character detection
            show: Display video while processing
            char_detect_interval: Detect characters every N frames (for performance)
            realtime_mode: Enable real-time optimizations (auto-detect for webcam)
        """
        # Auto-detect real-time mode for webcam
        is_webcam = isinstance(video_source, int) or str(video_source).isdigit()
        if realtime_mode is None:
            realtime_mode = is_webcam

        # Open video source
        if is_webcam:
            cap = cv2.VideoCapture(int(video_source))
            print(f"📹 Using webcam {video_source}")

            # Set real-time optimizations for webcam
            if realtime_mode:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for real-time
                # Try to set MJPEG codec for better performance
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc("M", "J", "P", "G"))
        else:
            cap = cv2.VideoCapture(str(video_source))
            print(f"📹 Processing video: {video_source}")

        if not cap.isOpened():
            print(f"❌ Cannot open video source: {video_source}")
            return

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"Video properties: {width}x{height} @ {fps} FPS")
        if realtime_mode:
            print("🚀 Real-time mode enabled for optimal performance")

        # Initialize video writer
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
            print(f"💾 Will save video to: {output_path}")

        frame_count = 0

        print("\n▶️ Processing... (press 'q' to quit)")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # Detect plates
                detections = self.detect_plates(frame, plate_conf)

                # Prepare text detection for tracking
                plate_texts = []
                text_confidences = []

                if self.use_char_detection and detections:
                    for i, (x1, y1, x2, y2, conf) in enumerate(detections):
                        plate_img = frame[y1:y2, x1:x2]

                        # Detect characters every N frames for performance
                        if frame_count % char_detect_interval == 0:
                            plate_text = self.read_plate_text(
                                plate_img, char_conf, visualize=False, debug=False
                            )
                            # Simple confidence estimation based on text length and detection confidence
                            text_conf = (
                                min(conf, 0.8) if len(plate_text.strip()) >= 3 else 0.3
                            )
                        else:
                            plate_text = ""
                            text_conf = 0.0

                        plate_texts.append(plate_text)
                        text_confidences.append(text_conf)

                # Update tracker with detections
                tracked_plates = self.tracker.update(
                    detections, plate_texts, text_confidences
                )

                # Draw tracked plates with professional UI
                self.tracker.draw_tracked_plates(frame, tracked_plates)

                # Draw professional stats panel
                active_plates = len([p for p in tracked_plates if p.stable_text])
                stats = {
                    "Frame": frame_count,
                    "Detected": len(detections),
                    "Tracked": len(tracked_plates),
                    "Active": active_plates,
                }
                self.tracker.ui_renderer.draw_stats_panel(frame, stats, "top-left")

                # Write frame
                if writer:
                    writer.write(frame)

                # Display frame
                if show:
                    window_name = (
                        "License Plate Detection - Real-time"
                        if realtime_mode
                        else "License Plate Detection"
                    )
                    cv2.imshow(window_name, frame)

                    # Use different wait times for real-time vs file processing
                    wait_time = 1 if realtime_mode else max(1, int(1000 / fps))
                    if cv2.waitKey(wait_time) & 0xFF == ord("q"):
                        print("\n⏹️ Stopped by user")
                        break

        except KeyboardInterrupt:
            print("\n⏹️ Interrupted by user")

        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()

            print(f"\n✅ Processed {frame_count} frames")
            if output_path:
                print(f"💾 Video saved to: {output_path}")
