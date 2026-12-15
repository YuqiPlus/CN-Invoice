"""Recover literal VAT values from explicit labels, independently of learned boxes.

This is a conservative fallback: no arithmetic, fuzzy digit substitution or
unlabelled biggest-number selection. Ambiguous anchors are returned separately.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Sequence

if TYPE_CHECKING:
    from .ocr import OCRLine


@dataclass(frozen=True)
class AnchoredValue:
    value: str
    line: OCRLine
    basis: str


@dataclass(frozen=True)
class _Text:
    compact: str


@dataclass(frozen=True)
class _JoinedLabel:
    bbox: tuple[float, float, float, float]
    page: int
    compact: str = '合计'

    @property
    def height(self):
        return self.bbox[3] - self.bbox[1]

    @property
    def cy(self):
        return (self.bbox[1] + self.bbox[3]) / 2


_NUMBER = r'-?\d[\d,]*(?:[.·]\d{1,2})?'
_MONEY = re.compile(rf'(?:CNY|RMB|[¥￥])?{_NUMBER}(?:[元圆](?:整|正)?)?', re.I)
_WRITTEN = re.compile(r'负?[零壹贰叁肆伍陆柒捌玖拾佰仟万亿]+[元圆]'
                      r'(?:[零壹贰叁肆伍陆柒捌玖]角)?(?:零?[壹贰叁肆伍陆柒捌玖]分)?[整正]?')
_CELL = re.compile(r'(?:[¥￥]|CNY|RMB)?[-−]?\d[\d,]*\.\d{2}', re.I)


def _cx(line):
    return (line.bbox[0] + line.bbox[2]) / 2


def _amount_header(rows, tax):
    """Recover a fragmented 金 额 only in the 金额 / 税率 / 税额 heading row."""
    rate = [x for x in rows if x.compact == '税率' and x.bbox[2] < tax.bbox[0]
            and abs(x.cy - tax.cy) <= max(x.height, tax.height)]
    if len(rate) != 1:
        return []
    parts = [x for x in rows if (x.compact in ('金', '额') or re.fullmatch(r'金[\u4e00-\u9fff]额', x.compact))
             and x.bbox[2] < rate[0].bbox[0]
             and abs(x.cy - rate[0].cy) <= max(x.height, rate[0].height)]
    parts.sort(key=_cx)
    if not parts or not re.fullmatch(r'金(?:[\u4e00-\u9fff]?额)?', ''.join(x.compact for x in parts)):
        return []
    if rate[0].bbox[0] - parts[0].bbox[2] > 6 * rate[0].height:
        return []
    first, last = parts[0], parts[-1]
    return [_JoinedLabel((first.bbox[0], first.bbox[1], last.bbox[2], last.bbox[3]), tax.page, '金额')]


def _table_pair(rows, headers, same_row, literal):
    """Read the two subtotal cells, never a pair from a detail line."""
    if any(len(column) != 1 for column in headers.values()):
        return {}
    amount, tax = headers['amount'][0], headers['tax'][0]
    gap = _cx(tax) - _cx(amount)
    if gap <= max(amount.height, tax.height) or not same_row(amount, tax):
        return {}
    labels = [x for x in rows if x.compact.rstrip(':：') == '合计']
    gross = [x for x in rows if '小写' in x.compact]
    written = [x for x in rows if '价税合计' in x.compact]
    if len(labels) > 1 or len(gross) > 1 or len(written) > 1:
        return {}
    # A photograph can lose half of the widely spaced 合 计. In this case
    # require both currency marks and the adjacent 价税合计 row as evidence.
    partial = not labels
    if partial:
        labels = [x for x in rows if x.compact in ('合', '计')]
        if len(gross) != 1 or len(written) != 1:
            return {}
    if len(labels) != 1:
        return {}
    label = labels[0]
    if label.bbox[2] >= amount.bbox[0] or label.cy <= max(amount.cy, tax.cy):
        return {}
    if any(same_row(label, x) and x.bbox[0] > label.bbox[2] and
           ('%' in x.compact or x.compact in ('免税', '不征税') or re.fullmatch(r'[*★]+', x.compact))
           for x in rows):
        return {}
    cells = {}
    for field, heading in [('amount', amount), ('tax', tax)]:
        choices = []
        for line in rows:
            if abs(_cx(line) - _cx(heading)) > .35 * gap or line.cy <= heading.cy:
                continue
            if not _CELL.fullmatch(line.compact):
                continue
            if partial and not line.compact.startswith(('¥', '￥')):
                continue
            # Check alignment against the nearby gross row too. A small
            # perspective change can skew the distant header's slope.
            if gross:
                h = max(gross[0].height, line.height)
                if not .55 * h < gross[0].cy - line.cy < 2.6 * h:
                    continue
            if not same_row(label, line):
                # Perspective can move the row by up to a line height. Bare
                # detail cells are unsafe in this wider band.
                if not line.compact.startswith(('¥', '￥')) or not written:
                    continue
                if abs(line.cy - label.cy) > max(label.height, line.height):
                    continue
                if not .55 < (written[0].cy - label.cy) / max(label.height, written[0].height) < 2.6:
                    continue
            value = literal(line.compact, field)
            if value is not None:
                choices.append(AnchoredValue(value, line, 'vat_subtotal_columns'))
        if len(choices) != 1:
            return {}
        cells[field] = choices[0]
    left, right = cells['amount'].line, cells['tax'].line
    if left.bbox[2] > right.bbox[0] or not same_row(left, right):
        return {}
    return cells


def anchored_vat_fields(lines: Sequence[OCRLine], decode: Callable) -> tuple[dict[str, AnchoredValue], set[str]]:
    """Return unambiguous labelled fields and conflicting field names.

    ``decode`` is the same literal money decoder used by the visual reader.
    Column headings, when unique, provide the slope of a photographed table row.
    """
    found: dict[str, list[AnchoredValue]] = {k: [] for k in ('amount', 'tax', 'total', 'invoice_number')}
    conflicts: set[str] = set()

    def literal(text, field):
        text = text.replace('−', '-').replace('－', '-')
        text = text.strip('()（）:：⊗× ')
        text = re.sub(r'^[.·](?=[¥￥])', '', text)
        if not (_MONEY.fullmatch(text) or _WRITTEN.fullmatch(text)):
            return None
        values = set(decode('vat.' + field, _Text(text)))
        return next(iter(values)) if len(values) == 1 else None

    for page in sorted({line.page for line in lines}):
        rows = [line for line in lines if line.page == page]
        headers = {name: [line for line in rows if line.compact == text]
                   for name, text in [('amount', '金额'), ('tax', '税额')]}
        if not headers['amount'] and len(headers['tax']) == 1:
            headers['amount'] = _amount_header(rows, headers['tax'][0])
        slope = 0.
        if all(len(headers[k]) == 1 for k in headers):
            a, b = headers['amount'][0], headers['tax'][0]
            dx = (b.bbox[0] + b.bbox[2] - a.bbox[0] - a.bbox[2]) / 2
            if dx > max(a.height, b.height):
                candidate = (b.cy - a.cy) / dx
                if abs(candidate) <= .15:
                    slope = candidate

        def same_row(a, b):
            dx = (b.bbox[0] + b.bbox[2] - a.bbox[0] - a.bbox[2]) / 2
            return abs(b.cy - a.cy - slope * dx) <= .75 * max(a.height, b.height, 1)

        # Printed VAT tables often space these two characters across a cell.
        # Join only a unique, aligned pair; a lone 计 never becomes a label.
        if not any(line.compact.rstrip(':：') == '合计' for line in rows):
            left = [line for line in rows if line.compact == '合']
            right = [line for line in rows if line.compact == '计']
            if len(left) == len(right) == 1:
                a, b = left[0], right[0]
                gap = b.bbox[0] - a.bbox[2]
                if (_cx(a) < _cx(b) and -.35 * min(a.height, b.height) <= gap <= 12 * max(a.height, b.height)
                        and same_row(a, b)):
                    rows.append(_JoinedLabel((a.bbox[0], min(a.bbox[1], b.bbox[1]),
                                              b.bbox[2], max(a.bbox[3], b.bbox[3])), page))

        def right_values(label, field, written=False):
            choices = []
            for line in rows:
                if line is label or line.bbox[0] < label.bbox[2] - .5 * label.height:
                    continue
                if not same_row(label, line):
                    continue
                text = line.compact.strip('⊗× ')
                if written and not _WRITTEN.fullmatch(text):
                    continue
                value = literal(text, field)
                if value is not None:
                    choices.append(AnchoredValue(value, line, 'label_same_row'))
            return choices

        for label in rows:
            text = label.compact
            number = re.fullmatch(r'(?:发票号码|No\.?)[:：]?(\d{8}|\d{20})', text, re.I)
            if number:
                found['invoice_number'].append(AnchoredValue(number.group(1), label, 'explicit_invoice_number'))
            elif re.fullmatch(r'(?:发票号码|No\.?)[：:]?', text, re.I):
                found['invoice_number'].extend(right_values(label, 'invoice_number'))

        lower = [line for line in rows if '小写' in line.compact]
        lower_values, upper_values = [], []
        # Repeated total labels on one page may represent multiple invoices.
        if len(lower) > 1:
            conflicts.add('total')
        for label in lower:
            suffix = label.compact.split('小写', 1)[1]
            value = literal(suffix, 'total')
            if value is not None:
                lower_values.append(AnchoredValue(value, label, 'explicit_lowercase_total'))
            else:
                lower_values.extend(right_values(label, 'total'))
        for label in rows:
            text = label.compact
            if '价税合计' in text and '大写' in text:
                suffix = text.split('大写', 1)[1].split('小写', 1)[0]
                value = literal(suffix, 'total')
                if value is not None:
                    upper_values.append(AnchoredValue(value, label, 'explicit_written_total'))
                else:
                    upper_values.extend(right_values(label, 'total', written=True))
            elif text.startswith('价税合计') and '小写' not in text:
                value = literal(text[len('价税合计'):], 'total')
                if value is not None:
                    lower_values.append(AnchoredValue(value, label, 'explicit_total'))
                elif text.rstrip(':：') == '价税合计':
                    lower_values.extend(right_values(label, 'total'))
        found['total'].extend(lower_values + upper_values)

        for label in rows:
            text = label.compact
            for field, names in [('amount', r'不含税金额|金额\(不含税\)|合计金额|金额合计'),
                                 ('tax', r'合计税额|税额合计')]:
                match = re.fullmatch(r'(?:' + names + r')[:：]?(.*)', text)
                if match:
                    value = literal(match.group(1), field)
                    if value is not None:
                        found[field].append(AnchoredValue(value, label, 'explicit_' + field))
                    else:
                        found[field].extend(right_values(label, field))
            combined = re.fullmatch(r'合计[:：]?([¥￥]' + _NUMBER + r')([¥￥]' + _NUMBER + r')', text)
            if combined:
                for field, part in zip(('amount', 'tax'), combined.groups()):
                    value = literal(part, field)
                    if value is not None:
                        found[field].append(AnchoredValue(value, label, 'explicit_aggregate_row'))
            if text.rstrip(':：') != '合计':
                continue
            # Require currency-marked values. Bare quantities and tax rates must
            # not become an amount/tax pair when a tax cell says exempt or ***.
            choices = [c for c in right_values(label, 'amount')
                       if re.match(r'^(?:CNY|RMB|[¥￥])', c.line.compact, re.I)]
            if len(choices) == 2:
                choices.sort(key=lambda c: c.line.bbox[0])
                left, right = choices[0].line, choices[1].line
                if left.bbox[2] > right.bbox[0] or not same_row(left, right):
                    continue
                for field, candidate in zip(('amount', 'tax'), choices):
                    basis = 'split_aggregate_row' if isinstance(label, _JoinedLabel) else 'explicit_aggregate_row'
                    found[field].append(AnchoredValue(candidate.value, candidate.line, basis))
            elif len(choices) == 1 and all(len(headers[k]) == 1 for k in ('amount', 'tax')):
                # An exempt/star tax cell is not numeric. Read the printed amount
                # independently only when both column headings establish its role.
                a, b = headers['amount'][0], headers['tax'][0]
                ax = (a.bbox[0] + a.bbox[2]) / 2
                bx = (b.bbox[0] + b.bbox[2]) / 2
                candidate = choices[0]
                cx = (candidate.line.bbox[0] + candidate.line.bbox[2]) / 2
                if bx > ax and ax - .5 * (bx - ax) <= cx < (ax + bx) / 2:
                    found['amount'].append(AnchoredValue(candidate.value, candidate.line,
                                                        'explicit_aggregate_amount_column'))

        for field, cell in _table_pair(rows, headers, same_row, literal).items():
            found[field].append(cell)

    selected = {}
    for field, candidates in found.items():
        values = {c.value for c in candidates}
        if len(values) > 1:
            conflicts.add(field)
        if len(values) == 1 and field not in conflicts:
            selected[field] = candidates[0]
    return selected, conflicts
