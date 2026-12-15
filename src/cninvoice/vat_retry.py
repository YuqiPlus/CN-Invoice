"""Targeted second pass over unreadable cells on a single VAT invoice."""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from PIL import Image, ImageFilter

from .ocr import OCRLine

ReadCrops = Callable[[Sequence[Image.Image]], list[tuple[str, float]]]
_MONEY = re.compile(r'(?:¥|RMB|CNY)?-?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2}')
_DAMAGED_UNIT = re.compile(r'(负?[零壹贰叁肆伍陆柒捌玖拾佰仟万亿]+)[圈图园圜]([整正])')


def _consensus(image, box, read: ReadCrops):
    """Return a literal reading only if two views agree, including sign and decimal."""
    x1, y1, x2, y2 = map(round, box)
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, image.width), min(y2, image.height)
    w, h = x2 - x1, y2 - y1
    if min(w, h) < 4 or w * h > 250_000 or w > h * 30:
        return None
    with image.crop((x1, y1, x2, y2)) as patch:
        gray = patch.convert('L').resize((3 * w, 3 * h), Image.Resampling.BICUBIC)
        with gray, gray.filter(ImageFilter.SHARPEN) as sharp:
            reads = read([gray, sharp])
    if len(reads) != 2 or not all(.90 <= score <= 1 for _, score in reads):
        return None
    first, second = [OCRLine(text, (x1, y1, x2, y2), score) for text, score in reads]
    if first.compact != second.compact:
        return None
    return OCRLine(first.text, first.bbox, min(first.score, second.score))


def retry_vat_lines(image: Image.Image, lines: Sequence[OCRLine], missing: set[str],
                    read: ReadCrops) -> list[OCRLine]:
    """Return revised OCR lines for another pass through the usual label checks."""
    revised = list(lines)
    headers = [x for x in lines if '价税合计' in x.compact and '大写' in x.compact]
    small = [x for x in lines if '小写' in x.compact]
    if len(headers) != 1 or len(small) != 1 or any(x.page != 1 for x in lines):
        return revised
    title, lower = headers[0], small[0]
    if title.bbox[2] >= lower.bbox[0]:
        return revised
    if 'total' in missing:
        # A damaged currency unit does not justify changing any digit or the sign.
        for i, line in enumerate(lines):
            match = _DAMAGED_UNIT.fullmatch(line.compact)
            if (match and title.bbox[2] <= line.bbox[0] < line.bbox[2] <= lower.bbox[0]
                    and abs(line.cy - title.cy) < max(title.height, line.height)):
                new = _consensus(image, line.bbox, read)
                if new and new.compact in {match[1] + unit + match[2] for unit in '元圆'}:
                    revised[i] = new
                break

    columns = [x for x in lines if x.compact == '金额']
    taxes = [x for x in lines if x.compact == '税额']
    if not missing.intersection({'amount', 'tax'}) or len(columns) != 1 or len(taxes) != 1:
        return revised
    col, tax = columns[0], taxes[0]
    if not title.bbox[2] < col.bbox[0] < col.bbox[2] < tax.bbox[0]:
        return revised
    # The subtotal is immediately above 小写, below the header. If there
    # are two possible rows, leave the result untouched.
    candidates = [(i, x) for i, x in enumerate(lines)
                  if col.bbox[0] - col.height <= (x.bbox[0] + x.bbox[2]) / 2 <= col.bbox[2] + 2 * col.height
                  and col.cy < x.cy and .60 * lower.height < lower.cy - x.cy < 2.1 * lower.height
                  and re.search(r'\d', x.compact)]
    if len(candidates) != 1:
        return revised
    i, cell = candidates[0]
    if 'amount' in missing and not _MONEY.fullmatch(cell.compact) and re.fullmatch(
            r'¥?-?\d{4,16}[\u4e00-\u9fff]?', cell.compact):
        new = _consensus(image, cell.bbox, read)
        if (new and _MONEY.fullmatch(new.compact) and new.compact.startswith('¥')
                and ('-' in new.compact) == ('-' in cell.compact)):
            revised[i] = new
    # Recover the label itself from the left column, never infer a subtotal
    # just because two numbers happen to be above the gross row.
    if not any(x.compact.rstrip(':') in ('合计', '合', '计') for x in lines):
        label = _consensus(image, (title.bbox[0], cell.bbox[1], title.bbox[2], cell.bbox[3]), read)
        if label and label.compact.rstrip(':') == '合计':
            revised.append(label)
    return revised
