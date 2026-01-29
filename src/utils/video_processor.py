"""Video processing utilities."""

import cv2
import numpy as np
from typing import Optional, Callable, Union
from pathlib import Path


class VideoProcessor:
    """Utility class for video processing operations."""

    def __init__(self, video_source: Union[int, str, Path]):
        """
        Initialize VideoProcessor.

        Args:
            video_source: Video file path or camera index
        """
        self.video_source = video_source
        self.cap = None
        self.fps = 0
        self.width = 0
        self.height = 0
        self.total_frames = 0

    def open(self) -> bool:
        """
        Open video source.

        Returns:
            True if successful, False otherwise
        """
        if isinstance(self.video_source, int):
            self.cap = cv2.VideoCapture(self.video_source)
        else:
            self.cap = cv2.VideoCapture(str(self.video_source))

        if not self.cap.isOpened():
            return False

        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        return True

    def process(
        self,
        frame_callback: Callable[[np.ndarray, int], np.ndarray],
        output_path: Optional[str] = None,
        show: bool = True,
        skip_frames: int = 0,
    ) -> int:
        """
        Process video frames with callback function.

        Args:
            frame_callback: Function to process each frame
            output_path: Path to save output video
            show: Display frames during processing
            skip_frames: Number of frames to skip between processing

        Returns:
            Number of frames processed
        """
        if not self.cap or not self.cap.isOpened():
            if not self.open():
                print("❌ Cannot open video source")
                return 0

        # Create video writer if output path provided
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                output_path, fourcc, self.fps, (self.width, self.height)
            )

        frame_count = 0
        processed_count = 0

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break

                frame_count += 1

                # Skip frames if specified
                if skip_frames > 0 and frame_count % (skip_frames + 1) != 0:
                    continue

                # Process frame
                processed_frame = frame_callback(frame, frame_count)
                processed_count += 1

                # Write frame
                if writer:
                    writer.write(processed_frame)

                # Display frame
                if show:
                    cv2.imshow("Video Processing", processed_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("\n⏹️ Stopped by user")
                        break

        except KeyboardInterrupt:
            print("\n⏹️ Interrupted by user")

        finally:
            if writer:
                writer.release()
            if show:
                cv2.destroyAllWindows()

        return processed_count

    def close(self) -> None:
        """Release video capture."""
        if self.cap:
            self.cap.release()

    def __enter__(self):
        """Context manager entry."""
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

    def get_frame(self, frame_number: int) -> Optional[np.ndarray]:
        """
        Get specific frame from video.

        Args:
            frame_number: Frame index

        Returns:
            Frame image or None if not available
        """
        if not self.cap or not self.cap.isOpened():
            if not self.open():
                return None

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = self.cap.read()

        return frame if ret else None
