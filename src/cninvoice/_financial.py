"""Strict decoding of literal Chinese financial amounts."""
import re
from decimal import Decimal

from .models import decimal_value

_DIGITS = dict(zip('零壹贰叁肆伍陆柒捌玖', range(10)))
_SMALL = {'拾': 10, '佰': 100, '仟': 1000}
_WRITTEN = re.compile(
    r'(负?)([零壹贰叁肆伍陆柒捌玖拾佰仟万亿]+)[元圆]'
    r'(?:([零壹贰叁肆伍陆柒捌玖])角)?(?:零?([壹贰叁肆伍陆柒捌玖])分)?[整正]?'
)


def financial_amount(text: str) -> str | None:
    """Decode a written financial amount, without combining invoice fields."""
    match = _WRITTEN.fullmatch(text)
    if not match:
        return None
    total = section = 0
    number = None
    last_small, last_big = 10_000, 1_000_000_000
    for char in match.group(2):
        if char in _DIGITS:
            if number not in (None, 0):
                return None
            number = _DIGITS[char]
        elif char in _SMALL:
            unit = _SMALL[char]
            if unit >= last_small or number == 0:
                return None
            if number is None and (char != '拾' or section or total):
                return None
            section += (1 if number is None else number) * unit
            number = None
            last_small = unit
        else:
            section += number or 0
            number = None
            unit = 10_000 if char == '万' else 100_000_000
            if section == 0 or unit >= last_big:
                return None
            total += section * unit
            section = 0
            last_small, last_big = 10_000, unit
    value = Decimal(total + section + (number or 0))
    value += Decimal(_DIGITS.get(match.group(3), 0)) / 10 + Decimal(_DIGITS.get(match.group(4), 0)) / 100
    if match.group(1):
        value = -value
    try:
        return str(decimal_value(value.quantize(Decimal('.01'))))
    except ValueError:
        return None
