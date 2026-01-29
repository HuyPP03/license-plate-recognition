#!/usr/bin/env python3
"""
Main entry point for License Plate Recognition System

This script provides a unified interface to run different detection modes:
- Image detection
- Video detection
- Webcam real-time detection

Usage examples:
    python main.py image --input data/test.jpg --output data/result.jpg
    python main.py video --input data/test.mp4 --output data/result.mp4
    python main.py webcam --camera 0 --save --output data/webcam.mp4
    python main.py webcam --camera 0 --width 1920 --height 1080 --fps 30
    python main.py webcam --camera 0 --tracking-smoothing 0.5  # Smooth tracking
    python main.py webcam --camera 0 --disable-tracking        # Disable tracking
"""

import sys
import argparse
import cv2
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

from src.core.detector import LicensePlateDetector
from config.config import DetectionConfig, DEFAULT_CONFIG


def create_base_parser():
    """Create base argument parser with common options."""
    parser = argparse.ArgumentParser(
        description="License Plate Recognition System",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Add subcommands
    subparsers = parser.add_subparsers(dest="mode", help="Detection mode")
    subparsers.required = True

    return parser, subparsers


def add_common_args(parser):
    """Add common arguments to parser."""
    # Model settings
    model_group = parser.add_argument_group("Model Settings")
    model_group.add_argument(
        "--plate-model",
        type=str,
        default="src/models/best.pt",
        help="Path to plate detection model",
    )
    model_group.add_argument(
        "--char-model",
        type=str,
        default="src/models/char_best.pt",
        help="Path to character detection model",
    )

    # Detection settings
    detection_group = parser.add_argument_group("Detection Settings")
    detection_group.add_argument(
        "--plate-conf",
        type=float,
        default=0.25,
        help="Confidence threshold for plate detection",
    )
    detection_group.add_argument(
        "--char-conf",
        type=float,
        default=0.15,
        help="Confidence threshold for character detection",
    )
    detection_group.add_argument(
        "--no-char-detection",
        action="store_true",
        help="Disable character recognition (only detect plates)",
    )

    # Enhancement settings
    enhancement_group = parser.add_argument_group("Enhancement Settings")
    enhancement_group.add_argument(
        "--no-enhancement", action="store_true", help="Disable image enhancement"
    )
    enhancement_group.add_argument(
        "--enhancement-method",
        type=str,
        default="lanczos",
        choices=["lanczos", "bicubic", "linear", "area"],
        help="Enhancement interpolation method",
    )
    enhancement_group.add_argument(
        "--target-height",
        type=int,
        default=120,
        help="Target height for image enhancement",
    )

    # Debug settings
    debug_group = parser.add_argument_group("Debug Settings")
    debug_group.add_argument("--debug", action="store_true", help="Enable debug output")
    debug_group.add_argument(
        "--visualize",
        action="store_true",
        help="Show detailed character detection visualization",
    )


def setup_image_parser(subparsers):
    """Setup image detection parser."""
    image_parser = subparsers.add_parser(
        "image", help="Detect license plates in images"
    )

    # Input/Output
    image_parser.add_argument(
        "--input", "-i", type=str, required=True, help="Input image path"
    )
    image_parser.add_argument(
        "--output", "-o", type=str, help="Output image path (optional)"
    )

    add_common_args(image_parser)
    return image_parser


def setup_video_parser(subparsers):
    """Setup video detection parser."""
    video_parser = subparsers.add_parser(
        "video", help="Detect license plates in videos"
    )

    # Input/Output
    video_parser.add_argument(
        "--input", "-i", type=str, required=True, help="Input video path"
    )
    video_parser.add_argument(
        "--output", "-o", type=str, help="Output video path (optional)"
    )
    video_parser.add_argument(
        "--no-display",
        action="store_true",
        help="Don't display video during processing",
    )

    # Performance settings
    perf_group = video_parser.add_argument_group("Performance Settings")
    perf_group.add_argument(
        "--char-interval", type=int, default=10, help="Detect characters every N frames"
    )
    perf_group.add_argument(
        "--skip-frames", type=int, default=0, help="Skip N frames between processing"
    )

    # Tracking settings
    tracking_group = video_parser.add_argument_group("Tracking Settings")
    tracking_group.add_argument(
        "--disable-tracking",
        action="store_true",
        help="Disable smooth tracking (may cause flickering)",
    )
    tracking_group.add_argument(
        "--tracking-smoothing",
        type=float,
        default=0.3,
        help="Bounding box smoothing factor (0-1, higher = more smoothing)",
    )

    add_common_args(video_parser)
    return video_parser


def setup_webcam_parser(subparsers):
    """Setup webcam detection parser."""
    webcam_parser = subparsers.add_parser(
        "webcam", help="Real-time license plate detection using webcam"
    )

    # Camera settings
    camera_group = webcam_parser.add_argument_group("Camera Settings")
    camera_group.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index (0 for default camera)",
    )
    camera_group.add_argument(
        "--width", type=int, default=1280, help="Camera frame width"
    )
    camera_group.add_argument(
        "--height", type=int, default=720, help="Camera frame height"
    )
    camera_group.add_argument("--fps", type=int, default=30, help="Camera FPS")
    camera_group.add_argument(
        "--buffer-size",
        type=int,
        default=1,
        help="Camera buffer size (1 for real-time)",
    )

    # Output settings
    output_group = webcam_parser.add_argument_group("Output Settings")
    output_group.add_argument("--save", action="store_true", help="Save output video")
    output_group.add_argument(
        "--output",
        type=str,
        default="data/webcam_output.mp4",
        help="Output video path",
    )
    output_group.add_argument(
        "--no-display", action="store_true", help="Don't display video (headless mode)"
    )

    # Performance settings
    perf_group = webcam_parser.add_argument_group("Performance Settings")
    perf_group.add_argument(
        "--char-interval", type=int, default=3, help="Detect characters every N frames"
    )
    perf_group.add_argument(
        "--skip-frames", type=int, default=0, help="Skip N frames between processing"
    )
    perf_group.add_argument("--show-fps", action="store_true", help="Show FPS counter")

    # Tracking settings
    tracking_group = webcam_parser.add_argument_group("Tracking Settings")
    tracking_group.add_argument(
        "--disable-tracking",
        action="store_true",
        help="Disable smooth tracking (may cause flickering)",
    )
    tracking_group.add_argument(
        "--tracking-smoothing",
        type=float,
        default=0.3,
        help="Bounding box smoothing factor (0-1, higher = more smoothing)",
    )

    add_common_args(webcam_parser)
    return webcam_parser


def create_detector(args):
    """Create detector instance from arguments."""
    print("📥 Initializing License Plate Detector...")

    detector = LicensePlateDetector(
        plate_model_path=args.plate_model,
        char_model_path=args.char_model,
        use_char_detection=not args.no_char_detection,
        use_enhancement=not args.no_enhancement,
        enhancement_method=args.enhancement_method,
        target_height=args.target_height,
    )

    # Configure tracking if available
    if hasattr(args, "disable_tracking") and hasattr(args, "tracking_smoothing"):
        if not args.disable_tracking:
            detector.tracker.bbox_smoothing_factor = args.tracking_smoothing
            print(f"✅ Smooth tracking enabled (smoothing: {args.tracking_smoothing})")
        else:
            print("⚠️ Tracking disabled - may experience flickering")

    return detector


def run_image_detection(args):
    """Run image detection mode."""
    print("🖼️ Image Detection Mode")
    print("=" * 50)

    # Check input file
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ Input image not found: {args.input}")
        return False

    # Create detector
    detector = create_detector(args)

    # Process image
    print(f"\n📷 Processing image: {args.input}")

    try:
        image, plate_texts = detector.process_image(
            image_path=args.input,
            output_path=args.output,
            plate_conf=args.plate_conf,
            char_conf=args.char_conf,
            visualize=args.visualize,
            debug=args.debug,
        )

        # Print results
        print("\n" + "=" * 60)
        print("🎯 DETECTION RESULTS")
        print("=" * 60)

        if plate_texts:
            for i, text in enumerate(plate_texts, 1):
                print(f"📋 Plate {i}: {text if text else 'No text detected'}")
        else:
            print("❌ No license plates detected")

        print("=" * 60)

        if args.output:
            print(f"💾 Output saved to: {args.output}")

        return True

    except Exception as e:
        print(f"❌ Error processing image: {e}")
        return False


def run_video_detection(args):
    """Run video detection mode."""
    print("🎬 Video Detection Mode")
    print("=" * 50)

    # Check input file
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ Input video not found: {args.input}")
        return False

    # Create detector
    detector = create_detector(args)

    # Process video
    print(f"\n🎥 Processing video: {args.input}")
    print("Press 'q' to stop processing")

    try:
        detector.process_video(
            video_source=args.input,
            output_path=args.output,
            plate_conf=args.plate_conf,
            char_conf=args.char_conf,
            show=not args.no_display,
            char_detect_interval=args.char_interval,
        )

        print(f"\n✅ Video processing complete!")
        if args.output:
            print(f"💾 Output saved to: {args.output}")

        return True

    except Exception as e:
        print(f"❌ Error processing video: {e}")
        return False


def setup_camera(camera_index, width, height, fps, buffer_size):
    """Setup camera with optimal settings."""
    print(f"📹 Setting up camera {camera_index}...")

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_index}")

    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)

    # Try to set MJPEG codec for better performance
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc("M", "J", "P", "G"))

    # Get actual properties
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print(
        f"✅ Camera initialized: {actual_width}x{actual_height} @ {actual_fps:.1f} FPS"
    )

    return cap


def run_webcam_detection(args):
    """Run webcam detection mode."""
    print("📹 Webcam Real-time Detection Mode")
    print("=" * 50)

    # Create detector
    detector = create_detector(args)

    # Setup camera
    try:
        cap = setup_camera(
            args.camera, args.width, args.height, args.fps, args.buffer_size
        )
    except RuntimeError as e:
        print(f"❌ {e}")
        return False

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
    print(f"⚙️ Settings: plate_conf={args.plate_conf}, char_conf={args.char_conf}")
    print(
        f"🚀 Performance: char_interval={args.char_interval}, skip_frames={args.skip_frames}"
    )
    if hasattr(args, "disable_tracking"):
        if args.disable_tracking:
            print("🎮 Controls: 'q' to quit, 's' to save frame, 'r' to reset cache")
        else:
            print("🎮 Controls: 'q' to quit, 's' to save frame, 'r' to reset tracker")
            print(
                "🎯 Smooth tracking enabled - reduced flickering and stable text display"
            )
    else:
        print("🎮 Controls: 'q' to quit, 's' to save frame, 'r' to reset cache")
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

            # Use tracking or original method based on settings
            if hasattr(args, "disable_tracking") and not args.disable_tracking:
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
            else:
                # Original method without tracking (may flicker)
                for i, (x1, y1, x2, y2, conf) in enumerate(detections):
                    plate_img = frame[y1:y2, x1:x2]

                    plate_text = ""
                    # Character detection with caching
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

                    # Draw detection
                    color = (0, 255, 0) if plate_text else (0, 165, 255)
                    thickness = 3 if plate_text else 2
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

                    # Draw label
                    label = f"{conf:.2f}"
                    if plate_text:
                        label += f" | {plate_text}"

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

            # Calculate FPS if needed
            current_fps = None
            if args.show_fps:
                fps_counter += 1
                if fps_counter % 30 == 0:
                    current_time = cv2.getTickCount()
                    current_fps = 30.0 / (
                        (current_time - fps_timer) / cv2.getTickFrequency()
                    )
                    fps_timer = current_time

            # Draw professional stats panel
            if hasattr(args, "disable_tracking") and not args.disable_tracking:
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
            else:
                stats = {
                    "Frame": frame_count,
                    "Plates": len(detections),
                    "Camera": args.camera,
                    "Resolution": f"{frame.shape[1]}x{frame.shape[0]}",
                    "Mode": "Basic",
                }
                if current_fps is not None:
                    stats["FPS"] = current_fps

                # Create a temporary UI renderer for basic mode
                from src.utils.ui_renderer import UIRenderer

                ui_renderer = UIRenderer()
                ui_renderer.draw_stats_panel(frame, stats, "top-right")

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
                    save_path = f"data/frame_{frame_count:06d}.jpg"
                    cv2.imwrite(save_path, frame)
                    print(f"📸 Frame saved: {save_path}")
                elif key == ord("r"):
                    # Reset cache and tracker
                    plate_text_cache.clear()
                    if hasattr(args, "disable_tracking") and not args.disable_tracking:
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

        return True


def main():
    """Main entry point."""
    # Create argument parser
    parser, subparsers = create_base_parser()

    # Setup subcommand parsers
    setup_image_parser(subparsers)
    setup_video_parser(subparsers)
    setup_webcam_parser(subparsers)

    # Parse arguments
    args = parser.parse_args()

    # Create data directory if it doesn't exist
    Path("data").mkdir(exist_ok=True)

    # Run appropriate mode
    success = False

    if args.mode == "image":
        success = run_image_detection(args)
    elif args.mode == "video":
        success = run_video_detection(args)
    elif args.mode == "webcam":
        success = run_webcam_detection(args)

    if success:
        print("\n🎉 Task completed successfully!")
    else:
        print("\n❌ Task failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
