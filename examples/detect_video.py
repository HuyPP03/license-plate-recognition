"""
Example: License Plate Detection on Video

This example demonstrates how to detect and recognize license plates in video files.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.core.detector import LicensePlateDetector


def main():
    """Main function for video detection."""

    # Initialize detector
    print("Initializing License Plate Detector...")
    detector = LicensePlateDetector(
        plate_model_path="src/models/best.pt",
        char_model_path="src/models/char_best.pt",
        use_char_detection=True,
        use_enhancement=True,
        enhancement_method="lanczos",
        target_height=150,
    )

    # Input and output paths
    video_path = "data/test_video.mp4"
    output_path = "data/output_video.mp4"

    # Check if video exists
    if not Path(video_path).exists():
        print(f"❌ Video not found: {video_path}")
        print("Please place your test video at: data/test_video.mp4")
        return

    # Process video
    print(f"\nProcessing video: {video_path}")
    print("Press 'q' to stop processing")

    detector.process_video(
        video_source=video_path,
        output_path=output_path,
        plate_conf=0.25,  # Confidence threshold for plate detection
        char_conf=0.15,  # Confidence threshold for character detection
        show=True,  # Display video while processing
        char_detect_interval=10,  # Detect characters every 10 frames
    )

    print(f"\n✅ Video processing complete!")
    print(f"Output saved to: {output_path}")


if __name__ == "__main__":
    main()
