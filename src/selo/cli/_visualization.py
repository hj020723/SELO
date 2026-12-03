"""Render training and diagnostic overlays in input-image coordinates."""

import numpy as np
from PIL import Image, ImageDraw


def draw_anchors(rgb: np.ndarray, anchors_yx: np.ndarray, grid_size: tuple[int, int]) -> Image.Image:
    """Place each marker at the center of its feature-grid cell."""
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    scale = np.array(rgb.shape[:2]) / grid_size
    for y, x in ((anchors_yx + 0.5) * scale).astype(int):
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), outline=(255, 0, 0), width=2)
    return image
