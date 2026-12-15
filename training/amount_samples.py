"""Generate labelled numeric strings with blur, print and camera artefacts."""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cninvoice._amount_pixels import ALPHABET, HEIGHT, WIDTH, prepare


def _glyphs(path):
    font = ImageFont.truetype(str(path), 40)
    top, bottom = font.getbbox('0123456789')[1::2]
    atlas = {}
    for char in ALPHABET + '()*:小写￥':
        x, y, r, b = font.getbbox(char)
        with Image.new('L', (max(1, r - min(x, 0)), max(1, bottom - top + 10))) as img:
            ImageDraw.Draw(img).text((-min(x, 0), 4 - top), char, font=font, fill=255)
            atlas[char] = np.array(img)
    return atlas


class AmountSamples:
    """Draw fresh prices per batch. The target retains punctuation seen in the crop."""
    def __init__(self, fonts):
        self.atlases = [_glyphs(path) for path in fonts if Path(path).is_file()]
        if not self.atlases:
            raise ValueError('Provide at least one font supporting digits and the yen sign')

    def draw(self, rng, *, negative_probability=.17):
        atlas = rng.choice(self.atlases)
        length = rng.choices(range(1, 10), [12, 20, 20, 18, 13, 9, 5, 2, 1])[0]
        whole = rng.randint(10 ** (length - 1) if length > 1 else 0, 10 ** length - 1)
        digits = f'{whole:,}' if rng.random() < .12 else str(whole)
        if rng.random() < .90:
            digits += '.' + rng.choice([f'{rng.randrange(100):02}', f'{rng.randrange(100):02}', '00'])
        sign = '-' if rng.random() < negative_probability else ''
        currency = '¥' if rng.random() < .68 else ''
        result = currency + sign + digits
        text = result
        if rng.random() < .24:
            text = rng.choice(['(小写)', '(小写):', '小写', ':', ')']) + text
        if rng.random() < .05:
            text, result = rng.choice(['***', '****', '小写', '¥', '']), ''
        tracking = rng.choice([-1, 0, 0, 1, 2, 4, 6])
        height = atlas['0'].shape[0]
        full = np.zeros((height, 1300), np.uint8)
        x = rng.randrange(2, 17)
        for char in text:
            glyph = atlas[char]
            end = x + glyph.shape[1]
            full[:, x:end] = np.maximum(glyph, full[:, x:end])
            x = end + tracking
            if char in '¥)-':
                x += rng.randrange(0, 9)
        right = x + rng.randrange(3, 23)
        ink = full[:, :right]
        ink = cv2.resize(ink, (max(12, int(right * rng.uniform(.75, 1.15))), height))
        if rng.random() < .34:
            op = rng.choice([cv2.erode, cv2.dilate])
            ink = op(ink, np.ones((2, 2), np.uint8))
        if rng.random() < .13:
            # Discontinuous dot-matrix printing.
            ink[rng.randrange(3)::rng.choice([3, 4, 5])] //= rng.choice([2, 4])
        return 255 - ink, result


def stamp_noise(gray, rng):
    """Simulate partial ink arcs crossing a numeric line, without any logo or text."""
    h, w = gray.shape
    mask = np.zeros_like(gray)
    radius = max(4, round(h * rng.uniform(1.8, 5.5)))
    x, y = rng.randrange(w), rng.randrange(h)
    theta = rng.uniform(0., 2 * np.pi)
    center = (round(x + radius * np.cos(theta)), round(y + radius * np.sin(theta)))
    pen = max(1, round(h * rng.uniform(.045, .15)))
    cv2.circle(mask, center, radius, 255, pen, cv2.LINE_AA)
    if rng.random() < .35:
        cv2.circle(mask, center, radius + 2 * pen + 1, 160, max(1, pen // 2), cv2.LINE_AA)
    for _ in range(rng.randrange(2, 10)):
        x1, y1 = rng.randrange(w), rng.randrange(h)
        x2, y2 = x1 + rng.randint(-h, h) // 2, y1 + rng.randint(-h, h) // 2
        cv2.line(mask, (x1, y1), (x2, y2), 195, max(1, pen // 2), cv2.LINE_AA)
    # Keep dark strokes visible, as on a sheet with translucent ink.
    mask = cv2.GaussianBlur(mask, (3, 3), .7)
    return cv2.subtract(
        gray, cv2.multiply(gray, mask, scale=rng.uniform(.14, .56) / 255.))


def degrade(gray, rng, easy=False, *, paper=False, tiny=False, stamp_probability=0.):
    """Perturb a line, including synthetic shadows, small print and ruling lines."""
    im = gray
    if tiny and np.median(im) < 95:
        im = 255 - im
    if stamp_probability and not easy and rng.random() < stamp_probability:
        im = stamp_noise(im, rng)
    if paper and not easy:
        h, w = im.shape
        if rng.random() < .55:
            # Vary the proportion of white space left by the detector.
            t, b = [int(h * rng.uniform(.01, .40)) for _ in range(2)]
            im = cv2.copyMakeBorder(im, t, b, 0, int(h * rng.random()), cv2.BORDER_CONSTANT, value=252)
        if rng.random() < .45:
            angle = rng.uniform(-7, 7)
            h, w = im.shape
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
            im = cv2.warpAffine(im, matrix, (w, h), borderValue=250)
        if rng.random() < .30:
            # Patchy ribbon ink and scanner stripes.
            im = im.copy()
            im[:, rng.randrange(2)::rng.randint(3, 7)] |= 80
            im[rng.randrange(2)::rng.randint(2, 6)] |= 112
        if rng.random() < .40:
            im = cv2.resize(im, (max(6, int(im.shape[1] * rng.uniform(.65, 1.5))), im.shape[0]))
    if rng.random() < .82:
        h, w = im.shape
        dy = rng.uniform(-.1, .1) * h
        m = np.float32([[1, rng.uniform(-.09, .09), .18 * h],
                        [dy / w, 1, abs(dy) + rng.uniform(0, .16) * h]])
        im = cv2.warpAffine(im, m, (int(w + .4 * h), int(h * 1.22 + abs(dy))),
                            flags=cv2.INTER_LINEAR, borderValue=255)
    if not easy and rng.random() < .48:
        im = im.copy()
        h, w = im.shape
        c = rng.randint(60, 227)
        if rng.random() < .65:
            y = rng.choice([rng.randrange(max(1, h // 7)), h - 1 - rng.randrange(max(1, h // 7))])
            cv2.line(im, (0, y), (w, y + rng.randrange(-2, 3)), c, 1)
        else:
            x = rng.choice([rng.randrange(max(1, h // 4)), w - 1 - rng.randrange(max(1, h // 4))])
            cv2.line(im, (x, 0), (x, h), c, 1)
    if tiny and not easy and rng.random() < .45:
        im = im.copy()
        h, w = im.shape
        x = w - 1 - rng.randrange(max(1, h // 5))
        cv2.line(im, (x, 0), (x + rng.randint(-2, 2), h), rng.randint(0, 154),
                 max(1, h // 30))
    if rng.random() < .91:
        h, w = im.shape
        low = rng.randint(20 if easy else (10 if tiny else 13), 29 if tiny else 38)
        im = cv2.resize(im, (max(6, round(w / h * low * rng.uniform(.85, 1.15))), low),
                        interpolation=cv2.INTER_AREA if low < h else cv2.INTER_CUBIC)
    if not easy and rng.random() < .54:
        im = cv2.GaussianBlur(im, (3, 3), rng.uniform(.25, .9))
    if not easy and rng.random() < .55:
        gain = rng.uniform(.25, 1.)
        a = im.astype(np.float32) * gain + (1 - gain) * 245
        noise = np.random.normal(0, rng.uniform(1, 7), im.shape).astype(np.float32)
        a += np.linspace(-rng.uniform(0, 18), 0, im.shape[1], dtype=np.float32)[None]
        im = np.clip(a + noise, 0, 255).astype(np.uint8)
    if not easy and rng.random() < .23:
        _, binary = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, rng.randrange(44, 95)])
        im = cv2.imdecode(binary, cv2.IMREAD_GRAYSCALE)
    return im
