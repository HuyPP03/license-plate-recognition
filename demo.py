#!/usr/bin/env python3
"""
Demo script for License Plate Recognition System

This script demonstrates various features and provides quick testing capabilities.
"""

import sys
import os
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

from src.core.detector import LicensePlateDetector
from config.config import DetectionConfig


def print_banner():
    """Print demo banner."""
    print("=" * 70)
    print("🚗 LICENSE PLATE RECOGNITION SYSTEM - DEMO")
    print("=" * 70)
    print("Chào mừng bạn đến với hệ thống nhận diện biển số xe!")
    print("Hệ thống hỗ trợ:")
    print("  📷 Nhận diện từ ảnh")
    print("  🎬 Nhận diện từ video")
    print("  📹 Nhận diện real-time từ webcam")
    print("=" * 70)


def check_models():
    """Check if model files exist."""
    print("\n🔍 Kiểm tra model files...")

    plate_model = "src/models/best.pt"
    char_model = "src/models/char_best.pt"

    plate_exists = Path(plate_model).exists()
    char_exists = Path(char_model).exists()

    print(
        f"  📦 Plate detection model: {'✅ Found' if plate_exists else '❌ Missing'} ({plate_model})"
    )
    print(
        f"  📦 Character detection model: {'✅ Found' if char_exists else '❌ Missing'} ({char_model})"
    )

    if not plate_exists:
        print(f"\n⚠️ Cảnh báo: Không tìm thấy model nhận diện biển số!")
        print(f"   Vui lòng đặt file model vào: {plate_model}")

    if not char_exists:
        print(f"\n⚠️ Cảnh báo: Không tìm thấy model nhận diện ký tự!")
        print(f"   Vui lòng đặt file model vào: {char_model}")
        print(f"   Hoặc sử dụng --no-char-detection để chỉ nhận diện biển số")

    return plate_exists, char_exists


def test_detector_initialization():
    """Test detector initialization."""
    print("\n🧪 Test khởi tạo detector...")

    try:
        detector = LicensePlateDetector(
            plate_model_path="src/models/best.pt",
            char_model_path="src/models/char_best.pt",
            use_char_detection=True,
            use_enhancement=True,
            enhancement_method="lanczos",
            target_height=120,
        )
        print("✅ Detector khởi tạo thành công!")
        return True
    except Exception as e:
        print(f"❌ Lỗi khởi tạo detector: {e}")
        return False


def check_camera():
    """Check camera availability."""
    print("\n📹 Kiểm tra camera...")

    import cv2

    for i in range(3):  # Check first 3 camera indices
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            print(f"  📷 Camera {i}: ✅ Available ({width}x{height} @ {fps:.1f} FPS)")
            cap.release()
        else:
            print(f"  📷 Camera {i}: ❌ Not available")

    cv2.destroyAllWindows()


def show_usage_examples():
    """Show usage examples."""
    print("\n📚 HƯỚNG DẪN SỬ DỤNG:")
    print("-" * 50)

    print("\n1. 📷 Nhận diện từ ảnh:")
    print("   python main.py image --input data/test.jpg --output data/result.jpg")
    print("   python main.py image -i data/test.jpg -o data/result.jpg --visualize")

    print("\n2. 🎬 Nhận diện từ video:")
    print("   python main.py video --input data/test.mp4 --output data/result.mp4")
    print("   python main.py video -i data/test.mp4 --char-interval 5")

    print("\n3. 📹 Nhận diện real-time từ webcam:")
    print("   python main.py webcam --camera 0")
    print("   python main.py webcam -c 0 --save --output data/webcam.mp4")
    print("   python main.py webcam -c 0 --width 1920 --height 1080 --fps 30")
    print("   python main.py webcam -c 0 --char-interval 2 --show-fps")

    print("\n4. ⚙️ Tùy chỉnh nâng cao:")
    print("   python main.py webcam -c 0 --plate-conf 0.3 --char-conf 0.2")
    print("   python main.py webcam -c 0 --no-enhancement --target-height 150")
    print("   python main.py webcam -c 0 --enhancement-method bicubic")

    print("\n5. 🐛 Debug và visualization:")
    print("   python main.py image -i data/test.jpg --debug --visualize")
    print("   python main.py webcam -c 0 --debug --show-fps")


def show_quick_start():
    """Show quick start guide."""
    print("\n🚀 QUICK START:")
    print("-" * 50)

    print("\n1. Chuẩn bị:")
    print("   - Đặt model files vào thư mục src/models/")
    print("   - Tạo thư mục data/ để lưu kết quả")

    print("\n2. Test webcam (khuyến nghị):")
    print("   python main.py webcam --camera 0")

    print("\n3. Test với ảnh:")
    print("   - Đặt ảnh test vào data/test.jpg")
    print("   - Chạy: python main.py image --input data/test.jpg")

    print("\n4. Các phím tắt khi chạy webcam:")
    print("   - 'q': Thoát")
    print("   - 's': Lưu frame hiện tại")
    print("   - 'r': Reset cache")


def interactive_demo():
    """Run interactive demo."""
    print("\n🎮 DEMO TƯƠNG TÁC:")
    print("-" * 50)

    while True:
        print("\nChọn chế độ demo:")
        print("1. 📹 Test webcam real-time")
        print("2. 📷 Test với ảnh mẫu")
        print("3. 🎬 Test với video mẫu")
        print("4. ⚙️ Hiển thị cấu hình")
        print("5. 🔍 Kiểm tra hệ thống")
        print("0. Thoát")

        choice = input("\nNhập lựa chọn (0-5): ").strip()

        if choice == "0":
            print("👋 Cảm ơn bạn đã sử dụng demo!")
            break
        elif choice == "1":
            print("\n🚀 Khởi động webcam demo...")
            os.system("python main.py webcam --camera 0 --show-fps --char-interval 3")
        elif choice == "2":
            image_path = input(
                "Nhập đường dẫn ảnh (hoặc Enter để dùng data/test.jpg): "
            ).strip()
            if not image_path:
                image_path = "data/test.jpg"
            print(f"\n📷 Xử lý ảnh: {image_path}")
            os.system(f"python main.py image --input {image_path} --visualize")
        elif choice == "3":
            video_path = input(
                "Nhập đường dẫn video (hoặc Enter để dùng data/test.mp4): "
            ).strip()
            if not video_path:
                video_path = "data/test.mp4"
            print(f"\n🎬 Xử lý video: {video_path}")
            os.system(f"python main.py video --input {video_path}")
        elif choice == "4":
            print("\n⚙️ Cấu hình mặc định:")
            config = DetectionConfig()
            for key, value in config.to_dict().items():
                print(f"   {key}: {value}")
        elif choice == "5":
            check_models()
            check_camera()
            test_detector_initialization()
        else:
            print("❌ Lựa chọn không hợp lệ!")


def main():
    """Main demo function."""
    print_banner()

    # Create data directory
    Path("data").mkdir(exist_ok=True)

    # Check system
    plate_ok, char_ok = check_models()
    check_camera()

    if plate_ok:
        detector_ok = test_detector_initialization()
    else:
        detector_ok = False

    # Show usage examples
    show_usage_examples()
    show_quick_start()

    # Interactive demo if system is ready
    if detector_ok:
        print("\n✅ Hệ thống sẵn sàng!")
        choice = input("\nBạn có muốn chạy demo tương tác? (y/n): ").strip().lower()
        if choice in ["y", "yes", "có"]:
            interactive_demo()
    else:
        print("\n⚠️ Hệ thống chưa sẵn sàng. Vui lòng kiểm tra lại model files.")

    print("\n🎉 Demo hoàn thành!")


if __name__ == "__main__":
    main()
