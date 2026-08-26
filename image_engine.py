"""
image_engine.py — 2D Spatial Filtering

Implements real-time 2D convolution and image processing filters
for the Signal Studio Image Filter mode.
"""

import cv2 as cv
import numpy as np

def apply_image_filter(image: np.ndarray, filter_type: str, intensity: float) -> np.ndarray:
    """
    Applies the specified 2D filter to the BGR image.
    
    Args:
        image: Original BGR numpy array
        filter_type: String name of the filter ("None", "Blur", "Sharpen", "Edge", "Emboss", "Grayscale")
        intensity: Float from 0.0 to 1.0 controlling the filter strength
        
    Returns:
        Filtered image (BGR or Grayscale as BGR)
    """
    if image is None or filter_type == "None":
        return image

    if filter_type == "Blur":
        # Map intensity [0, 1] to kernel size [1, 31] (must be odd)
        k_size = int(intensity * 15) * 2 + 1
        if k_size < 3:
            return image
        return cv.GaussianBlur(image, (k_size, k_size), 0)

    elif filter_type == "Sharpen":
        # Unsharp mask approach
        # intensity controls the weight of the high-pass signal
        blur_k = 9
        blurred = cv.GaussianBlur(image, (blur_k, blur_k), 0)
        # alpha = 1.0 + intensity*3.0, beta = -intensity*3.0
        alpha = 1.0 + (intensity * 3.0)
        beta = -(intensity * 3.0)
        return cv.addWeighted(image, alpha, blurred, beta, 0)

    elif filter_type == "Edge":
        # Sobel edge detection
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        
        # We can use intensity to control a threshold or just display raw gradient
        sobelx = cv.Sobel(gray, cv.CV_64F, 1, 0, ksize=3)
        sobely = cv.Sobel(gray, cv.CV_64F, 0, 1, ksize=3)
        mag = np.sqrt(sobelx**2 + sobely**2)
        
        # Prevent division by zero
        max_val = np.max(mag)
        if max_val > 0:
            mag = np.uint8(255 * mag / max_val)
        else:
            mag = np.uint8(mag)
        
        threshold = int((1.0 - intensity) * 255)
        _, edges = cv.threshold(mag, threshold, 255, cv.THRESH_BINARY)
        
        return cv.cvtColor(edges, cv.COLOR_GRAY2BGR)

    elif filter_type == "Emboss":
        # Define emboss kernel based on intensity (direction)
        # Intensity 0 -> 1 sweeps angle from -45 to 45 or similar
        # For simplicity, we just do a static emboss with scaling
        kernel = np.array([[0, -1, -1],
                           [1,  0, -1],
                           [1,  1,  0]])
        # Scale kernel by intensity
        scaled_kernel = kernel * (0.1 + intensity * 2.0)
        
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        embossed = cv.filter2D(gray, -1, scaled_kernel)
        embossed = cv.add(embossed, 128) # bias for gray background
        return cv.cvtColor(embossed, cv.COLOR_GRAY2BGR)

    elif filter_type == "Grayscale":
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        
        # Intensity controls brightness
        # intensity 0.5 -> 0 bias
        # intensity 0.0 -> -127 bias
        # intensity 1.0 -> +127 bias
        bias = int((intensity - 0.5) * 255)
        
        # Add bias
        gray_int = cv.add(gray.astype(np.int16), bias)
        gray = np.clip(gray_int, 0, 255).astype(np.uint8)
        
        return cv.cvtColor(gray, cv.COLOR_GRAY2BGR)

    return image
