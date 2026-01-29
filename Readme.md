# License Plate Recognition System

Hệ thống nhận diện biển số xe chuyên nghiệp sử dụng YOLO26, với khả năng xử lý ảnh nâng cao và sắp xếp ký tự thông minh.

## ✨ Tính năng chính

- 🚗 **Nhận diện biển số**: Phát hiện chính xác sử dụng YOLO26
- 🔤 **Nhận diện ký tự**: Phát hiện từng ký tự với độ chính xác cao
- 🎨 **Tăng cường ảnh**: Pipeline xử lý tiên tiến (upscaling, khử nhiễu, làm sắc nét, tăng cường độ tương phản)
- 📊 **Sắp xếp ký tự thông minh**: Sắp xếp ký tự đa dòng thông minh
- 📹 **Xử lý real-time**: Hỗ trợ ảnh, video và webcam
- 🎯 **Tracking mượt mà**: Giảm thiểu nháy nháy, hiển thị ổn định trong video
- 🔧 **Cấu hình linh hoạt**: Tham số linh hoạt cho các tình huống khác nhau
- 🚀 **Hiệu suất cao**: Tối ưu hóa cho xử lý real-time
- 🎮 **Giao diện thân thiện**: Script main.py với args linh hoạt

## Project Structure

```
license_plate_recognition/
├── src/
│   ├── core/
│   │   ├── __init__.py
│   │   ├── detector.py          # Main detector class
│   │   ├── enhancer.py          # Image enhancement pipeline
│   │   ├── sorter.py            # Character sorting algorithm
│   │   └── tracker.py           # Smooth tracking for video
│   ├── models/                  # YOLO model files (.pt)
│   └── utils/
│       ├── __init__.py
│       ├── visualization.py     # Visualization utilities
│       └── video_processor.py   # Video processing utilities
├── config/
│   ├── __init__.py
│   └── config.py                # Configuration management
├── tests/                       # Unit tests
├── examples/
│   ├── detect_image.py          # Image detection example
│   ├── detect_video.py          # Video detection example
│   ├── detect_webcam.py         # Webcam detection example
│   └── compare_tracking.py      # Demo so sánh tracking
├── data/                        # Sample data
├── requirements.txt
├── setup.py
└── README.md
```

## Installation

### Prerequisites
- Python 3.8+
- CUDA (optional, for GPU acceleration)

### Install Dependencies

```bash
pip install -r requirements.txt
```

## 🚀 Quick Start

### 1. Chuẩn bị Models

Đặt các model YOLO đã train vào thư mục `src/models/`:
- `best.pt` - Model nhận diện biển số
- `char_best.pt` - Model nhận diện ký tự

### 2. Chạy Demo

```bash
# Chạy demo tương tác
python demo.py

# Hoặc sử dụng script main với args linh hoạt
python main.py --help
```

### 3. Sử dụng Main Script (Khuyến nghị)

#### 📷 Nhận diện từ ảnh:
```bash
python main.py image --input data/test.jpg --output data/result.jpg
python main.py image -i data/test.jpg --visualize --debug
```

#### 🎬 Nhận diện từ video:
```bash
python main.py video --input data/test.mp4 --output data/result.mp4
python main.py video -i data/test.mp4 --char-interval 5 --no-display
```

#### 📹 Nhận diện real-time từ webcam (Tính năng chính):
```bash
# Cơ bản
python main.py webcam --camera 0

# Nâng cao với tùy chỉnh
python main.py webcam -c 0 --width 1920 --height 1080 --fps 30
python main.py webcam -c 0 --save --output data/webcam.mp4
python main.py webcam -c 0 --char-interval 2 --show-fps
python main.py webcam -c 0 --plate-conf 0.3 --char-conf 0.2

# Hiệu suất cao
python main.py webcam -c 0 --char-interval 1 --buffer-size 1 --show-fps
```

### 4. Sử dụng trực tiếp trong code

```python
from src.core.detector import LicensePlateDetector

detector = LicensePlateDetector(
    plate_model_path='src/models/best.pt',
    char_model_path='src/models/char_best.pt',
    use_enhancement=True,
    enhancement_method='lanczos',
    target_height=150
)

# Xử lý ảnh
image, texts = detector.process_image(
    'path/to/image.jpg',
    output_path='output.jpg',
    plate_conf=0.25,
    char_conf=0.15,
    visualize=True
)

# Xử lý video
detector.process_video(
    video_source='path/to/video.mp4',
    output_path='output.mp4',
    plate_conf=0.25,
    char_conf=0.15,
    show=True
)

# Webcam real-time (tối ưu hóa)
detector.process_video(
    video_source=0,  # 0 cho webcam mặc định
    plate_conf=0.25,
    char_conf=0.15,
    show=True,
    char_detect_interval=3,  # Tối ưu cho real-time
    realtime_mode=True  # Bật chế độ real-time
)
```

## Configuration

You can customize the detection parameters:

```python
from config.config import DetectionConfig

config = DetectionConfig(
    plate_confidence=0.25,
    char_confidence=0.15,
    enhancement_method='lanczos',  # 'lanczos', 'bicubic', 'linear'
    target_height=150,
    denoise=True,
    sharpen=True,
    contrast=True
)

detector = LicensePlateDetector.from_config(config)
```

## Advanced Usage

### Character Sorting Parameters

```python
from src.core.sorter import CharacterSorter

sorter = CharacterSorter(
    y_cluster_method='adaptive',
    x_overlap_threshold=0.5,
    min_char_height=5,
    min_confidence=0.15
)
```

### Image Enhancement Pipeline

```python
from src.core.enhancer import LicensePlateEnhancer

enhancer = LicensePlateEnhancer(
    upscale_method='lanczos',
    target_height=64,
    min_scale=1.0,
    max_scale=4.0
)

enhanced_image, scale_factor = enhancer.enhance(
    image,
    denoise=True,
    sharpen=True,
    contrast=True,
    debug=True
)
```

## Performance Tips

1. **GPU Acceleration**: Use CUDA-enabled PyTorch for faster processing
2. **Batch Processing**: Process multiple images in batches
3. **Video Optimization**: Adjust `char_detect_interval` for better performance
4. **Model Optimization**: Use TensorRT or ONNX for deployment

## Examples

See the `examples/` directory for more detailed usage examples:
- `detect_image.py` - Single image processing
- `detect_video.py` - Video file processing
- `detect_webcam.py` - Real-time webcam detection
- `compare_tracking.py` - Demo so sánh tracking vs non-tracking

### 🎯 Tính năng Tracking mới

Hệ thống hiện đã tích hợp **smooth tracking** để giảm thiểu hiện tượng nháy nháy trong video:

#### Webcam với Tracking (Mặc định):
```bash
python examples/detect_webcam.py --camera 0
```

#### Webcam không có Tracking (có thể nháy nháy):
```bash
python examples/detect_webcam.py --camera 0 --disable-tracking
```

#### Tùy chỉnh độ mượt:
```bash
python examples/detect_webcam.py --tracking-smoothing 0.5  # 0-1, càng cao càng mượt
```

#### Demo so sánh:
```bash
python examples/compare_tracking.py  # Hiển thị 2 cửa sổ để so sánh
```

**Lợi ích của Tracking:**
- ✅ Giảm nháy nháy bounding box
- ✅ Text hiển thị ổn định hơn
- ✅ Theo dõi ID từng biển số
- ✅ Tự động lọc text không ổn định

## Requirements

- Python >= 3.8
- OpenCV >= 4.5.0
- PyTorch >= 1.10.0
- ultralytics >= 8.0.0
- numpy >= 1.21.0
- scikit-learn >= 0.24.0

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📚 Training Guide

### Dataset Preparation

#### 1. **Biển số xe (License Plate Detection)**
- **Nguồn**: Kaggle dataset
- **Model**: YOLO26n (nano model cho hiệu suất tối ưu)
- **Format**: YOLO format (images + annotations)

#### 2. **Nhận diện ký tự (Character Recognition)**
- **Nguồn**: Roboflow dataset
- **Model**: YOLO26n
- **Format**: YOLO format (chuẩn Roboflow)

### Training Instructions

Chi tiết quá trình huấn luyện được tài liệu hóa trong các Jupyter Notebooks:

```bash
# Huấn luyện nhận diện biển số
jupyter notebook notebooks/train_plate_detection.ipynb

# Huấn luyện nhận diện ký tự
jupyter notebook notebooks/train_character_detection.ipynb
```

### Training Notebooks Overview

#### 📔 `train_plate_detection.ipynb`
- Chuẩn bị dataset Kaggle
- Cấu hình YOLO26n cho phát hiện biển số
- Huấn luyện và đánh giá mô hình
- Export model sang định dạng `.pt`

#### 📔 `train_character_detection.ipynb`
- Chuẩn bị dataset Roboflow
- Cấu hình YOLO26n cho phát hiện ký tự
- Huấn luyện với augmentation
- Validate và optimize mô hình

### Model Files

Sau khi huấn luyện, đặt các file model trong `src/models/`:

```
src/models/
├── best.pt              # Model biển số từ train_plate_detection.ipynb
└── char_best.pt        # Model ký tự từ train_character_detection.ipynb
```

### Training Parameters

**YOLOv8n Configuration:**
- **Epochs**: 100-150 (tùy chỉnh theo convergence)
- **Batch Size**: 16-32 (tùy theo GPU memory)
- **Learning Rate**: 0.01 (default)
- **Augmentation**: Enabled (rotation, flip, brightness, etc.)

### Performance Metrics

Sau huấn luyện, kiểm tra các metrics trong notebooks:
- **mAP50**: Mean Average Precision at IoU=0.5
- **mAP50-95**: Mean Average Precision at IoU=0.5:0.95
- **Precision & Recall**: Độ chính xác và khả năng phát hiện