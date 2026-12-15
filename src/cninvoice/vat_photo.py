"""Optional second view of a photographed, rectangular VAT table."""
from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class PreparedVATPhoto:
    image: Image.Image
    _size: tuple[int, int]
    _inverse: tuple[float, ...]

    def map_bbox(self, bbox: Box) -> Box:
        """Enclose all four transformed corners in source-image coordinates."""
        a, b, c, d, e, f, g, h, i = self._inverse
        w, height = self._size
        xs, ys = [], []
        for x in (bbox[0], bbox[2]):
            for y in (bbox[1], bbox[3]):
                z = g*x + h*y + i
                xs.append(min(float(w), max(0., (a*x + b*y + c) / z)))
                ys.append(min(float(height), max(0., (d*x + e*y + f) / z)))
        return min(xs), min(ys), max(xs), max(ys)


def _line_parameters(lines):
    """Intercept, slope and span in centered, approximately deskewed coordinates."""
    x, y = lines.mean(axis=1).T
    dx, dy = (lines[:, 1] - lines[:, 0]).T
    slope = dy / dx
    return y - x*slope, slope, abs(dx)


def _fit_family(lines, np):
    # In a perspective view, the slope of parallel lines varies linearly
    # with their intercept. Downweight short segments and outlying edges.
    pos, slope, span = _line_parameters(lines)
    design = np.column_stack((np.ones_like(pos), pos))
    weight = span
    for _ in range(3):
        tilt, convergence = np.linalg.lstsq(
            design * weight[:, None], slope * weight, rcond=None)[0]
        weight = span / np.maximum(1., abs(slope - tilt - convergence*pos) / .01)
    return tilt, np.clip(convergence, -.25, .25)


def _table(lines, np):
    """Match the broad rows and the narrow gross row, in either orientation."""
    y, _, span = _line_parameters(lines)
    candidates = np.flatnonzero(span > .21)
    if not 4 <= len(candidates) <= 48:
        return None

    # Typical relative heights of the top, item header, two total-row
    # borders and bottom. Allow a broken border on a folded or stamped page.
    pattern = np.array([0., .225, .685, .772, 1.])
    best, selected = 3.7, None
    for first in candidates:
        for last in candidates:
            height = y[last] - y[first]
            if not .24 < abs(height) < .56:
                continue
            target = y[first] + height * pattern
            error = (target[:, None] - y[candidates]) / height
            weights = np.maximum(0., 1. - (error / .076)**2) * np.minimum(1., span[candidates] / .35)
            scores = weights.max(axis=1)
            if scores.sum() > best:
                chosen = candidates[weights.argmax(axis=1)][scores > 0]
                if len(set(chosen)) == len(chosen):
                    best, selected = scores.sum(), lines[chosen]
    return selected


def _transform(gray, cv2, np):
    h, w = gray.shape
    scale = max(w, h)
    segments = cv2.createLineSegmentDetector(0).detect(gray)[0]
    if segments is None:
        return None
    lines = (segments.reshape(-1, 2, 2) - [w/2, h/2]) / scale
    delta = lines[:, 1] - lines[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    if (lengths >= .10).sum() < 8:
        return None
    angles = np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))
    bins = np.bincount(np.rint(angles).astype(int) % 180,
                       weights=lengths**2 * (lengths >= .10), minlength=180)
    peak = np.argmax(sum(np.roll(bins, offset) for offset in range(-2, 3)))
    offsets = (angles - peak + 90) % 180 - 90
    across = (abs(offsets) < 4) & (lengths >= .10)
    if not across.any():
        return None
    angle = peak + np.average(offsets[across], weights=lengths[across]**2)
    rotation = cv2.getRotationMatrix2D((0, 0), angle, 1.)[:, :2]
    aligned = lines @ rotation.T
    vertical = aligned[(abs((angles-angle) % 180 - 90) < 9) & (lengths >= .10)]
    if len(vertical) < 4:
        return None
    table = _table(aligned[across], np)
    if table is None:
        return None

    a, b = _fit_family(table, np)
    c, d = _fit_family(vertical[:, :, ::-1], np)
    # Align the two families at once to remove both shear and keystone.
    warp = np.array([[1., -c, 0.], [-a, 1., 0.],
                     [(b-a*d)/(1-a*c), (d-c*b)/(1-a*c), 1.]])
    y, _, _ = _line_parameters(table)
    if y[-1] < y[0]:
        warp[:2] *= -1.
    corners = np.column_stack((table.reshape(-1, 2), np.ones(len(table)*2))) @ warp.T
    corners = corners[:, :2] / corners[:, 2:]
    left, top = corners.min(axis=0)
    right, bottom = corners.max(axis=0)
    # Keep space outside the ruled area for the title, number and footer.
    width = max(right - left, abs(y[-1] - y[0]) * 2.14)
    if not .46 < width < 1.4:
        return None
    x0 = (left + right)/2 - .61*width
    y0 = top - .43*(bottom-top)
    factor = 1550 / (1.22*width)
    size = 1550, round(factor * 1.61*(bottom-top))
    if not 400 <= size[1] <= 1500:
        return None
    output = np.array([[factor, 0., -x0*factor], [0., factor, -y0*factor], [0., 0., 1.]])
    rotate = np.eye(3)
    rotate[:2, :2] = rotation / scale
    rotate[:2, 2] = -rotate[:2, :2] @ [w/2, h/2]
    return output @ warp @ rotate, size


def prepare_vat_photo(image: Image.Image) -> PreparedVATPhoto | None:
    """Straighten a single VAT grid for local OCR, retaining the original evidence frame."""
    if not isinstance(image, Image.Image) or min(image.size) < 180:
        return None
    try:
        import cv2
        import numpy as np
    except (ImportError, OSError):
        return None

    try:
        # Estimate the local paper brightness from a closing wider than the
        # printed strokes. Division suppresses uneven lighting without a hard
        # threshold that could erase faint decimal points.
        with image.convert("L") as gray:
            gray.thumbnail((1200, 1200))
            pixels = np.asarray(gray)
        h, w = pixels.shape
        background = cv2.morphologyEx(pixels, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        flat = cv2.divide(pixels, cv2.GaussianBlur(background, (7, 7), 0), scale=255)
        view = _transform(flat, cv2, np)
        if view is None:
            return None
        matrix, size = view
        inverse = np.diag([image.width / w, image.height / h, 1.]) @ np.linalg.inv(matrix)
        # The inverse must be finite throughout the output rectangle.
        z = [inverse[2] @ (x, y, 1.) for x in (0, size[0]) for y in (0, size[1])]
        if not np.isfinite(inverse).all() or min(z) <= 1e-6:
            return None
        enhanced = cv2.addWeighted(flat, 2.6, cv2.GaussianBlur(flat, (5, 5), 0), -1., -153)
        warped = cv2.warpPerspective(enhanced, matrix, size, flags=cv2.INTER_CUBIC, borderValue=255)
        return PreparedVATPhoto(Image.fromarray(warped).convert("RGB"), image.size,
                                tuple(map(float, inverse.ravel())))
    except (AttributeError, OSError, ValueError, cv2.error, np.linalg.LinAlgError):
        return None
