"""
Example: License Plate Detection on Images

This example demonstrates how to detect and recognize license plates in images.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.core.detector import LicensePlateDetector


def main():
    """Main function for image detection."""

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
    image_path = "data/test_image.jpg"
    output_path = "data/output_image.jpg"

    # Check if image exists
    if not Path(image_path).exists():
        print(f"❌ Image not found: {image_path}")
        print("Please place your test image at: data/test_image.jpg")
        return

    # Process image
    print(f"\nProcessing image: {image_path}")
    image, plate_texts = detector.process_image(
        image_path=image_path,
        output_path=output_path,
        plate_conf=0.25,  # Confidence threshold for plate detection
        char_conf=0.15,  # Confidence threshold for character detection
        visualize=True,  # Show character detection details
        debug=False,  # Enable debug output
    )

    # Print results
    print("\n" + "=" * 60)
    print("DETECTION RESULTS")
    print("=" * 60)

    if plate_texts:
        for i, text in enumerate(plate_texts, 1):
            print(f"Plate {i}: {text}")
    else:
        print("No license plates detected")

    print("=" * 60)


if __name__ == "__main__":
    main()
