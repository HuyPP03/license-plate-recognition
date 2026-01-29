"""
Example: Real-time License Plate Detection using Webcam

This example demonstrates real-time license plate detection and recognition using webcam
with enhanced real-time performance and flexible argument handling.
"""

import sys
import argparse
import cv2
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.core.detector import LicensePlateDetector
from config.config import DetectionConfig


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Real-time License Plate Detection using Webcam",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Camera settings
    parser.add_argument(
        "--camera",
        "-c",
        type=int,
        default=0,
        help="Camera index (0 for default camera, 1 for external camera)",
    )
    parser.add_argument(
        "--width", "-w", type=int, default=1280, help="Camera frame width"
    )
    parser.add_argument(
        "--height", "-h", type=int, default=720, help="Camera frame height"
    )
    parser.add_argument("--fps", type=int, default=30, help="Camera FPS")

    # Model settings
    parser.add_argument(
        "--plate-model",
        type=str,
        default="src/models/best.pt",
        help="Path to plate detection model",
    )
    parser.add_argument(
        "--char-model",
        type=str,
        default="src/models/char_best.pt",
        help="Path to character detection model",
    )

    # Detection settings
    parser.add_argument(
        "--plate-conf",
        type=float,
        default=0.25,
        help="Confidence threshold for plate detection",
    )
    parser.add_argument(
        "--char-conf",
        type=float,
        default=0.15,
        help="Confidence threshold for character detection",
    )
    parser.add_argument(
        "--char-interval",
        type=int,
        default=3,
        help="Detect characters every N frames (lower = more accurate, higher = faster)",
    )

    # Enhancement settings
    parser.add_argument(
        "--no-enhancement", action="store_true", help="Disable image enhancement"
    )
    parser.add_argument(
        "--enhancement-method",
        type=str,
        default="lanczos",
        choices=["lanczos", "bicubic", "linear", "area"],
        help="Enhancement interpolation method",
    )
    parser.add_argument(
        "--target-height",
        type=int,
        default=120,
        help="Target height for image enhancement",
    )

    # Output settings
    parser.add_argument("--save", "-s", action="store_true", help="Save output video")
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="data/webcam_output.mp4",
        help="Output video path",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Don't display video (useful for headless mode)",
    )

    # Performance settings
    parser.add_argument(
        "--skip-frames",
        type=int,
        default=0,
        help="Skip N frames between processing (for better performance)",
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=1,
        help="Camera buffer size (1 for real-time, higher for stability)",
    )

    # Tracking settings
    parser.add_argument(
        "--disable-tracking",
        action="store_true",
        help="Disable smooth tracking (may cause flickering)",
    )
    parser.add_argument(
        "--tracking-smoothing",
        type=float,
        default=0.3,
        help="Bounding box smoothing factor (0-1, higher = more smoothing)",
    )

    # Debug settings
    parser.add_argument("--debug", action="store_true", help="Enable debug output")
    parser.add_argument("--show-fps", action="store_true", help="Show FPS counter")

    return parser.parse_args()


def setup_camera(camera_index, width, height, fps, buffer_size):
    """Setup camera with optimal settings for real-time processing."""
    print(f"📹 Setting up camera {camera_index}...")

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_index}")

    # Set camera properties for better real-time performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)  # Reduce buffer for real-time

    # Try to set additional properties for better performance
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc("M", "J", "P", "G"))

    # Get actual properties
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print(
        f"✅ Camera initialized: {actual_width}x{actual_height} @ {actual_fps:.1f} FPS"
    )

    return cap


def main():
    """Main function for webcam detection with flexible arguments."""
    args = parse_arguments()

    print("🚀 Real-time License Plate Detection")
    print("=" * 50)

    # Initialize detector
    print("📥 Initializing License Plate Detector...")
    detector = LicensePlateDetector(
        plate_model_path=args.plate_model,
        char_model_path=args.char_model,
        use_char_detection=True,
        use_enhancement=not args.no_enhancement,
        enhancement_method=args.enhancement_method,
        target_height=args.target_height,
    )

    # Configure tracker if not disabled
    if not args.disable_tracking:
        detector.tracker.bbox_smoothing_factor = args.tracking_smoothing
        print(f"✅ Smooth tracking enabled (smoothing: {args.tracking_smoothing})")
    else:
        print("⚠️ Tracking disabled - may experience flickering")

    # Setup camera
    try:
        cap = setup_camera(
            args.camera, args.width, args.height, args.fps, args.buffer_size
        )
    except RuntimeError as e:
        print(f"❌ {e}")
        return

    # Setup video writer if needed
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            args.output,
            fourcc,
            args.fps,
            (
                int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            ),
        )
        print(f"💾 Will save video to: {args.output}")

    # Performance tracking
    frame_count = 0
    plate_text_cache = {}
    fps_counter = 0
    fps_timer = cv2.getTickCount()

    print(f"\n▶️ Starting real-time detection...")
    print(f"Settings: plate_conf={args.plate_conf}, char_conf={args.char_conf}")
    print(
        f"Performance: char_interval={args.char_interval}, skip_frames={args.skip_frames}"
    )
    if args.disable_tracking:
        print("Press 'q' to quit, 's' to save current frame, 'r' to reset cache")
    else:
        print("Press 'q' to quit, 's' to save current frame, 'r' to reset tracker")
        print("🎯 Smooth tracking enabled - reduced flickering and stable text display")
    print("-" * 60)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to read frame from camera")
                break

            frame_count += 1

            # Skip frames for performance if specified
            if args.skip_frames > 0 and frame_count % (args.skip_frames + 1) != 0:
                if not args.no_display:
                    cv2.imshow("License Plate Detection", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                continue

            # Detect plates
            detections = detector.detect_plates(frame, args.plate_conf)

            if args.disable_tracking:
                # Original method without tracking (may flicker)
                for i, (x1, y1, x2, y2, conf) in enumerate(detections):
                    plate_img = frame[y1:y2, x1:x2]

                    plate_text = ""
                    # Character detection with caching for performance
                    if detector.use_char_detection:
                        cache_key = f"{i}_{x1}_{y1}_{x2}_{y2}"

                        if frame_count % args.char_interval == 0:
                            plate_text = detector.read_plate_text(
                                plate_img,
                                args.char_conf,
                                visualize=False,
                                debug=args.debug,
                            )
                            plate_text_cache[cache_key] = plate_text
                        elif cache_key in plate_text_cache:
                            plate_text = plate_text_cache[cache_key]

                    # Draw detection with enhanced visualization
                    color = (
                        (0, 255, 0) if plate_text else (0, 165, 255)
                    )  # Green if text, orange if no text
                    thickness = 3 if plate_text else 2
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

                    # Enhanced label
                    label = f"{conf:.2f}"
                    if plate_text:
                        label += f" | {plate_text}"

                    # Draw label with background
                    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(
                        frame, (x1, y1 - h - 10), (x1 + w + 10, y1), color, -1
                    )
                    cv2.putText(
                        frame,
                        label,
                        (x1 + 5, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 0),
                        2,
                    )
            else:
                # Use smooth tracking method
                plate_texts = []
                text_confidences = []

                if detector.use_char_detection and detections:
                    for i, (x1, y1, x2, y2, conf) in enumerate(detections):
                        plate_img = frame[y1:y2, x1:x2]

                        # Detect characters every N frames for performance
                        if frame_count % args.char_interval == 0:
                            plate_text = detector.read_plate_text(
                                plate_img,
                                args.char_conf,
                                visualize=False,
                                debug=args.debug,
                            )
                            # Simple confidence estimation
                            text_conf = (
                                min(conf, 0.8) if len(plate_text.strip()) >= 3 else 0.3
                            )
                        else:
                            plate_text = ""
                            text_conf = 0.0

                        plate_texts.append(plate_text)
                        text_confidences.append(text_conf)

                # Update tracker with detections
                tracked_plates = detector.tracker.update(
                    detections, plate_texts, text_confidences
                )

                # Draw tracked plates with professional UI
                detector.tracker.draw_tracked_plates(frame, tracked_plates)

            # Calculate FPS if needed
            current_fps = None
            if args.show_fps:
                fps_counter += 1
                if fps_counter % 30 == 0:  # Update every 30 frames
                    current_time = cv2.getTickCount()
                    current_fps = 30.0 / (
                        (current_time - fps_timer) / cv2.getTickFrequency()
                    )
                    fps_timer = current_time

            # Draw professional stats panel
            if args.disable_tracking:
                stats = {
                    "Frame": frame_count,
                    "Plates": len(detections),
                    "Camera": args.camera,
                    "Resolution": f"{frame.shape[1]}x{frame.shape[0]}",
                    "Mode": "Basic",
                }
                if current_fps is not None:
                    stats["FPS"] = current_fps

                # Create temporary UI renderer for basic mode
                from src.utils.ui_renderer import UIRenderer

                ui_renderer = UIRenderer()
                ui_renderer.draw_stats_panel(frame, stats, "top-right")
            else:
                active_plates = len([p for p in tracked_plates if p.stable_text])
                stats = {
                    "Frame": frame_count,
                    "Detected": len(detections),
                    "Tracked": len(tracked_plates),
                    "Active": active_plates,
                    "Camera": args.camera,
                    "Resolution": f"{frame.shape[1]}x{frame.shape[0]}",
                    "Mode": "Tracking ON",
                }
                if current_fps is not None:
                    stats["FPS"] = current_fps
                detector.tracker.ui_renderer.draw_stats_panel(frame, stats, "top-right")

            # Write frame if saving
            if writer:
                writer.write(frame)

            # Display frame
            if not args.no_display:
                cv2.imshow("License Plate Detection - Real-time", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    print("\n⏹️ Stopped by user")
                    break
                elif key == ord("s"):
                    # Save current frame
                    save_path = f"data/frame_{frame_count:06d}.jpg"
                    cv2.imwrite(save_path, frame)
                    print(f"📸 Frame saved: {save_path}")
                elif key == ord("r"):
                    # Reset cache and tracker
                    plate_text_cache.clear()
                    if not args.disable_tracking:
                        detector.tracker.reset()
                        print("🔄 Cache and tracker reset")
                    else:
                        print("🔄 Cache reset")

    except KeyboardInterrupt:
        print("\n⏹️ Interrupted by user")

    finally:
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

        print(f"\n✅ Processed {frame_count} frames")
        if args.save:
            print(f"💾 Video saved to: {args.output}")


if __name__ == "__main__":
    main()
