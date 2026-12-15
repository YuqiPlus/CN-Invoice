"""Cropped-line normalization shared by training and CPU inference."""
import cv2
import numpy as np

ALPHABET = '0123456789.-,¥'
HEIGHT, WIDTH = 32, 224


def prepare(gray):
    """Map a short text line to normalized ink on a zero background."""
    height, width = gray.shape
    w = max(4, min(WIDTH, round(width * HEIGHT / height)))
    small = cv2.resize(gray, (w, HEIGHT), interpolation=cv2.INTER_CUBIC)
    if np.median(small) < 95:
        small = 255 - small
    low, high = np.percentile(small, (3, 87))
    output = np.zeros((HEIGHT, WIDTH), np.float32)
    output[:, :w] = np.clip((float(high) - small.astype(np.float32)) / max(15., high - low), 0, 1)
    return output
