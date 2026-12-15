"""Photographed VAT table augmentation for the 320px training input only."""
from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageFilter


def project_boxes(boxes, matrix, size):
    """Transform all four corners and clip partially visible cells to the page."""
    corners = boxes[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
    hom = corners @ matrix[:, :2].T + matrix[:, 2]
    points = hom[:, :, :2] / hom[:, :, 2:]
    coords = np.concatenate((points.min(axis=1), points.max(axis=1)), axis=1)
    return np.clip(coords, 0, size).astype(np.float32)


def _projection(size, rng):
    # Preserve glyph handedness. Printed pages may be sideways, rarely upside down.
    turn = rng.choices([0, 90, -90, 180], weights=[80, 10, 8, 2])[0]
    angle = np.deg2rad(turn + rng.uniform(-6, 6))
    scale = rng.uniform(.81, 1.03)
    u, v = scale * np.cos(angle), scale * np.sin(angle)
    center = np.array([[1, 0, -size / 2], [0, 1, -size / 2], [0, 0, 1]])
    rotation = np.array([[u, -v + rng.uniform(-.04, .04), 0],
                         [v, u, 0],
                         [rng.uniform(-.09, .09) / size, rng.uniform(-.09, .09) / size, 1]])
    offset = size * min(.055, max(.018, (1 - scale) / 2))
    restore = np.array([[1, 0, size / 2 + rng.uniform(-offset, offset)],
                        [0, 1, size / 2 + rng.uniform(-offset, offset)], [0, 0, 1]])
    return restore @ rotation @ center


def augment_vat(pixels, boxes, rng=random):
    """Keep some unmodified examples and perturb geometry independently of lighting."""
    size = pixels.shape[0]
    if pixels.shape != (size, size, 3):
        raise ValueError('Expected a square RGB training image')
    if rng.random() < .14:
        return pixels, boxes
    image = Image.fromarray(pixels)
    if rng.random() < .81:
        matrix = _projection(size, rng)
        inv = np.linalg.inv(matrix)
        bg = rng.choice([115, 185, 236, 248, 255])
        image = image.transform(image.size, Image.Transform.PERSPECTIVE,
                                tuple((inv / inv[2, 2]).flat[:8]),
                                Image.Resampling.BILINEAR, fillcolor=(bg, bg, bg))
        boxes = project_boxes(boxes, matrix, size)
    if rng.random() < .32:
        low = int(size * rng.uniform(.58, .93))
        image = image.resize((low, low), Image.Resampling.BILINEAR).resize(
            (size, size), Image.Resampling.BILINEAR)
    if rng.random() < .18:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(.25, .7)))
    if rng.random() < .65:
        gain = rng.uniform(.6, 1.23)
        offset = rng.uniform(-36, 6)
        lut = np.clip((np.arange(256) - 235) * gain + 235 + offset, 0, 255)
        image = image.point(lut.astype('uint8').tolist() * 3)
    if rng.random() < .38:
        light = Image.new('L', (2, 2))
        light.putdata([rng.randint(140, 255) for _ in range(4)])
        image = Image.composite(image, Image.new('RGB', image.size, (20, 20, 20)),
                                light.resize(image.size, Image.Resampling.BILINEAR))
    return np.array(image), boxes
