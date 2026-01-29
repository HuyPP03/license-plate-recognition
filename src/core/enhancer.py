"""
License Plate Enhancer Module

This module provides image enhancement functionality for license plate recognition,
including upscaling, denoising, contrast enhancement, and sharpening.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


class LicensePlateEnhancer:
    """
    Pipeline for enhancing license plate and character images.

    Scales images to target height and applies various enhancement techniques
    to improve character recognition accuracy.
    """

    def __init__(
        self,
        upscale_method: str = "lanczos",
        target_height: int = 64,
        min_scale: float = 1.0,
        max_scale: float = 4.0,
    ):
        """
        Initialize LicensePlateEnhancer.

        Args:
            upscale_method: Interpolation method ('bicubic', 'lanczos', 'linear', 'area')
            target_height: Target height in pixels for scaling
            min_scale: Minimum scale factor
            max_scale: Maximum scale factor
        """
        self.upscale_method = upscale_method.lower()
        self.target_height = target_height
        self.min_scale = min_scale
        self.max_scale = max_scale

        # Map method names to OpenCV interpolation flags
        self.interp_methods = {
            "bicubic": cv2.INTER_CUBIC,
            "lanczos": cv2.INTER_LANCZOS4,
            "linear": cv2.INTER_LINEAR,
            "area": cv2.INTER_AREA,  # Best for downscaling
        }

        if self.upscale_method not in self.interp_methods:
            print(f"  ⚠️ Unknown method '{self.upscale_method}', using 'lanczos'")
            self.upscale_method = "lanczos"

        print(
            f"✅ Enhancer initialized: {self.upscale_method}, "
            f"target_height={target_height}"
        )

    def calculate_scale_factor(self, image_height: int) -> float:
        """
        Calculate scale factor based on current and target height.

        Args:
            image_height: Current image height in pixels

        Returns:
            Scale factor (clamped within min_scale and max_scale)
        """
        if image_height == 0:
            return 1.0

        scale = self.target_height / image_height

        # Clamp scale factor to valid range
        scale = max(self.min_scale, min(scale, self.max_scale))

        return scale

    def enhance(
        self,
        image: np.ndarray,
        denoise: bool = True,
        sharpen: bool = True,
        contrast: bool = True,
        binarize: bool = False,
        debug: bool = False,
    ) -> Tuple[np.ndarray, float]:
        """
        Complete enhancement pipeline.

        Args:
            image: Input image (BGR format)
            denoise: Apply denoising
            sharpen: Apply sharpening
            contrast: Apply contrast enhancement
            binarize: Apply binarization
            debug: Display intermediate steps

        Returns:
            Tuple of (enhanced_image, scale_factor)
        """
        if debug:
            print(f"\n{'='*60}")
            print(f"ENHANCEMENT PIPELINE")
            print(f"{'='*60}")
            print(f"Input size: {image.shape}")

        result = image.copy()
        h, w = result.shape[:2]

        # Calculate scale factor
        scale_factor = self.calculate_scale_factor(h)

        if debug:
            print(f"\n📏 Scaling:")
            print(f"   Current height: {h}")
            print(f"   Target height: {self.target_height}")
            print(f"   Scale factor: {scale_factor:.2f}x")

        # Step 1: Denoise (on small image - faster)
        if denoise and scale_factor > 1.2:  # Only denoise if significant upscaling
            result = self._denoise(result)
            if debug:
                print("\n1. After Denoising:")

        # Step 2: Upscale
        result = self._upscale(result, scale_factor)
        if debug:
            print(f"\n2. After Upscale ({scale_factor:.2f}x):")
            print(f"   Size: {result.shape}")

        # Step 3: Enhance contrast
        if contrast:
            result = self._enhance_contrast(result)
            if debug:
                print("\n3. After Contrast Enhancement:")

        # Step 4: Sharpen
        if sharpen:
            result = self._sharpen(result)
            if debug:
                print("\n4. After Sharpening:")

        # Step 5: Binarize (optional)
        if binarize:
            result = self._binarize(result)
            if debug:
                print("\n5. After Binarization:")

        if debug:
            print(f"\nFinal size: {result.shape}")
            print(f"{'='*60}\n")

        return result, scale_factor

    def _upscale(self, image: np.ndarray, scale_factor: float) -> np.ndarray:
        """
        Upscale image by scale factor.

        Args:
            image: Input image
            scale_factor: Scale multiplier

        Returns:
            Scaled image
        """
        if abs(scale_factor - 1.0) < 0.01:  # No scaling needed
            return image

        h, w = image.shape[:2]
        new_h = int(h * scale_factor)
        new_w = int(w * scale_factor)

        interp = self.interp_methods[self.upscale_method]

        # Use INTER_AREA for downscaling (better quality)
        if scale_factor < 1.0:
            interp = cv2.INTER_AREA

        return cv2.resize(image, (new_w, new_h), interpolation=interp)

    def _denoise(self, image: np.ndarray) -> np.ndarray:
        """
        Apply denoising to image.

        Args:
            image: Input image

        Returns:
            Denoised image
        """
        h, w = image.shape[:2]

        if h < 40 or w < 40:
            # Very small image -> Use bilateral filter (faster)
            return cv2.bilateralFilter(image, 5, 50, 50)
        else:
            # Larger image -> Use Non-Local Means (better quality)
            return cv2.fastNlMeansDenoisingColored(
                image, None, h=10, hColor=10, templateWindowSize=7, searchWindowSize=21
            )

    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization).

        Args:
            image: Input image

        Returns:
            Contrast-enhanced image
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)

        # Merge channels and convert back to BGR
        lab = cv2.merge([l, a, b])
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        return result

    def _sharpen(self, image: np.ndarray) -> np.ndarray:
        """
        Sharpen image using Unsharp Masking.

        Args:
            image: Input image

        Returns:
            Sharpened image
        """
        gaussian = cv2.GaussianBlur(image, (0, 0), 2.0)
        sharpened = cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)

        return sharpened

    def _binarize(self, image: np.ndarray) -> np.ndarray:
        """
        Binarize image using adaptive thresholding.

        Args:
            image: Input image

        Returns:
            Binarized image
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Apply adaptive thresholding
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11,
            C=2,
        )

        # Convert back to BGR for consistency
        result = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

        return result
