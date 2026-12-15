"""Optional local CTC second pass over the three printed VAT amount cells."""
from __future__ import annotations

import re
import threading
from collections import defaultdict
from decimal import Decimal
from itertools import product
from pathlib import Path

from ._financial import financial_amount
from ._vat_qr import vat_codes
from ._vat_verify import _BLOCK, _MONEY, _balanced, _drop, _set, _warn
from .bundles import amount_runtime_metadata
from .errors import RecognitionError
from .models import InvoiceKind, decimal_value
from .ocr import OCRLine

_LITERAL = re.compile(r'¥?-?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,16})\.[0-9]{2}')
_MARKER = re.compile(r'\*+|免税|不征税')


def _money(text):
    if not _LITERAL.fullmatch(text):
        return None
    try:
        return decimal_value(text)
    except ValueError:
        return None


def _decode(logits):
    """Collapse adjacent labels, retaining repeated digits separated by a blank."""
    import numpy as np
    from ._amount_pixels import ALPHABET

    prob = np.exp(logits - logits.max(axis=-1, keepdims=True))
    prob /= prob.sum(axis=-1, keepdims=True)
    for row in prob:
        last, text, scores = 0, '', []
        for i, token in enumerate(row.argmax(axis=1)):
            if token:
                score = float(row[i, token])
                if token == last:
                    scores[-1] = max(scores[-1], score)
                else:
                    text += ALPHABET[token - 1]
                    scores.append(score)
            last = token
        yield text, sum(scores) / len(scores) if scores else 0.


def _rectangles(image, detections, lines):
    """Try the detector and at most one aligned text line per field."""
    for field in _MONEY:
        found = [d for d in detections if d['field'] == 'vat.' + field and d['page'] == 1]
        if not found:
            continue
        best = max(found, key=lambda d: d['score'])
        x, y, r, b = best['bbox']
        h = b - y
        if not 4 <= h <= r - x <= 24 * h or best['score'] < .4:
            continue
        aligned = [line for line in lines if line.page == 1 and re.search(r'\d', line.compact)
                   and abs(line.cy - (b + y) / 2) <= .5 * h and .5 * h < line.height < 2 * h
                   and min(r, line.bbox[2]) - max(x, line.bbox[0]) > .45 * (r - x)]
        if len(aligned) > 1:
            continue
        boxes = [best['bbox']] + [line.bbox for line in aligned]
        seen = set()
        for left, top, right, bottom in boxes:
            height = bottom - top
            if right - left > 18 * height:
                continue
            for dx, dy in ((0., 0.), (.12, .1), (.32, .1), (.45, .25), (.75, 0.), (.75, .12)):
                box = (max(0, round(left - dx * height)), max(0, round(top - dy * height)),
                       min(image.width, round(right + dx * height)),
                       min(image.height, round(bottom + dy * height)))
                w, h2 = box[2] - box[0], box[3] - box[1]
                if box in seen or min(w, h2) < 4 or w * h2 > 250_000:
                    continue
                seen.add(box)
                yield field, box


def _candidates(readings):
    """Require at least two distinct crop bounds with the same signed price."""
    votes = defaultdict(dict)
    for field, line in readings:
        value = _money(line.text)
        if value is not None and .90 <= line.score <= 1.:
            votes[field, value][tuple(line.bbox)] = line
    out = {k: {} for k in _MONEY}
    for (key, value), matches in votes.items():
        if len(matches) >= 2:
            out[key][value] = max(matches.values(), key=lambda x: x.score)
    return out


def _layout(net, tax, gross):
    if not net or not gross or (tax is not None and (
            net.bbox[2] >= tax.bbox[0] or abs(net.cy - tax.cy) > .8 * max(net.height, tax.height))):
        return False
    return all(.55 < (gross.cy - x.cy) / max(x.height, gross.height) < 3.5
               for x in (net, tax) if x is not None)


def _proof(result, field):
    obj = result['_ocr_evidence'].get(field)
    if obj and obj.get('bbox') and obj.get('page') == 1 and obj.get('text'):
        return OCRLine(obj['text'], tuple(obj['bbox']), obj.get('score') or 0.)


def _resolve(image, result, lines, candidates):
    old = {k: decimal_value(result.get(k)) for k in _MONEY}
    proof = {k: _proof(result, k) for k in _MONEY}
    written = financial_amount(result.get('total_in_words') or '')
    marks = [line for line in lines if _MARKER.fullmatch(line.compact)]
    options = {}
    for k in _MONEY:
        # A minus sign on an existing reading must not disappear during a retry.
        options[k] = {v: line for v, line in candidates[k].items()
                      if old[k] is None or v.is_signed() == old[k].is_signed()}
        if old[k] is not None and proof[k] is not None:
            options[k][old[k]] = proof[k]

    solutions = []
    for net, tax, gross in product(*(options[k] for k in _MONEY)):
        if net + tax != gross or (written is not None and Decimal(written) != gross):
            continue
        triple = dict(amount=net, tax=tax, total=gross)
        a, t, g = (options[k][triple[k]] for k in _MONEY)
        if not _layout(a, t, g) or any(m.bbox[0] >= a.bbox[2] and
                abs(m.cy - a.cy) < max(a.height, m.height) for m in marks):
            continue
        if sum(triple[k] in candidates[k] for k in _MONEY) < 2:
            continue
        solutions.append(triple)

    # Allow a missing printed gross to be recovered independently even when the
    # tax cell is unreadable. The net must also be visible in a different row.
    net = old['amount']
    if (not solutions and net is not None and old['tax'] is None and old['total'] is None
            and not options['tax'] and net in candidates['amount']
            and set(options['total']) == {net} and options['total'][net].text.startswith('¥')
            and (written is None or Decimal(written) == net)
            and _layout(proof['amount'], None, options['total'][net])):
        solutions.append(dict(amount=net, tax=None, total=net))

    if len(solutions) != 1:
        # In some layouts the detector assigns the gross cell to tax as well.
        # Drop that duplicate only with a visible tax marker on the subtotal row.
        if (not solutions and net is not None and net == old['tax'] == old['total']
                and proof['tax'] and proof['tax'] == proof['total']
                and _layout(proof['amount'], None, proof['total'])
                and net in candidates['amount'] and net in candidates['total']
                and any(m.bbox[0] > proof['amount'].bbox[2] and
                        abs(m.cy - proof['amount'].cy) < m.height for m in marks)):
            _drop(result, 'tax')
            _warn(result, 'vat_tax_marker', '税额栏有非数字标记，已移除重复定位的合计数，请核对原件', 'tax')
        elif (not solutions and all(v is not None for v in old.values()) and written is None
              and len(candidates['total']) == 1 and old['total'] not in candidates['total']
              and not vat_codes(image)):
            # Both the printed subtotals and the retry conflict with the first
            # gross. Neither gross has enough support to return as a value.
            _drop(result, 'total')
            _warn(result, 'vat_amount_conflict', '原合计与小计之和及复读结果均不相符，合计已留空，请核对原件')
        elif any(old[k] is not None and candidates[k] and old[k] not in candidates[k] for k in _MONEY):
            _warn(result, 'vat_amount_conflict', '金额模型与原识别结果不一致，无法确认唯一组合，请核对原件', None)
        return

    solution = solutions[0]
    codes = vat_codes(image)
    if len(codes) > 1 or any(code.number != result.get('invoice_number') or
            (code.money != solution['total'] and not (code.invoice_code and code.money == solution['amount']))
            for code in codes):
        _warn(result, 'vat_qr_conflict', '二维码无法核对本次补读金额，未采用补读值，请核对原件')
        return
    for key, value in solution.items():
        if value == old[key]:
            continue
        _set(result, key, str(value), candidates[key][value])
        result.get('_vision_anchor_recoveries', {}).pop(key, None)
        result['_ocr_issues'] = [i for i in result['_ocr_issues'] if not (
            i.get('field') == key and i['code'] in ('vat_value_uncertain', 'vat_label_recovery'))]
        _warn(result, 'vat_amount_recovery', '已用金额模型复读票面数字，请核对原件', key)


class AmountReader:
    def __init__(self, directory: Path, threads: int):
        amount_runtime_metadata(directory / 'amount.json')
        self.path = directory / 'amount.onnx'
        if not self.path.is_file():
            raise RecognitionError('A local amount.onnx model is required')
        self.session = None
        self.threads = threads
        self.lock = threading.Lock()

    def read(self, image, boxes):
        import numpy as np
        import onnxruntime as ort
        from ._amount_pixels import ALPHABET, WIDTH, prepare

        with self.lock:
            if self.session is None:
                options = ort.SessionOptions()
                options.intra_op_num_threads = self.threads
                options.inter_op_num_threads = 1
                self.session = ort.InferenceSession(str(self.path), sess_options=options,
                                                    providers=['CPUExecutionProvider'])
        pixels = []
        for _, box in boxes:
            with image.crop(box) as crop, crop.convert('L') as gray:
                pixels.append(prepare(np.asarray(gray)))
        logits = self.session.run(['logits'], {'images': np.stack(pixels)[:, None]})[0]
        if logits.shape != (len(boxes), WIDTH // 4, len(ALPHABET) + 1) or not np.isfinite(logits).all():
            raise ValueError('Unexpected amount model output')
        return [(field, OCRLine(text, box, score))
                for (field, box), (text, score) in zip(boxes, _decode(logits))]

    def refine(self, image, result):
        if (result.get('kind') != InvoiceKind.VAT or result.get('document_count', 1) != 1
                or not result.get('_vision_detections') or _balanced(result)
                or any(i['code'] in _BLOCK | {'vat_tax_marker', 'vat_photo_recovery'}
                       for i in result['_ocr_issues'])):
            return
        lines = [OCRLine(**v) for v in result['_ocr_lines']]
        if (result.get('total') is not None and result['total'] == result.get('amount')
                and result.get('tax') is None and any(_MARKER.fullmatch(x.compact) for x in lines)):
            return
        boxes = list(_rectangles(image, result['_vision_detections'], lines))
        if not boxes:
            return
        try:
            reads = self.read(image, boxes)
        except Exception:
            # The optional model must not lose the original page recognition.
            _warn(result, 'vat_amount_unavailable', '金额模型无法运行，保留原识别结果，请核对原件', None)
            return
        _resolve(image, result, lines, _candidates(reads))
