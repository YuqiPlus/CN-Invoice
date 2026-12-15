from dataclasses import asdict, replace

import pytest
from PIL import Image

from cninvoice._vat_route import paper_vat_number, route_page
from cninvoice.errors import RecognitionError
from cninvoice.ocr import OCRLine
from cninvoice.profiles import DocumentProfile, route_profile
from cninvoice.vision import VatOCRBackend


def line(text, x, y):
    return OCRLine(text, (x, y, x + 60, y + 10), .98)


SIZE = (600, 375)
SERIAL = line('Ｎｏ．１２３４５６７８', 480, 25)
WORDS = line('合计（大写）', 45, 250)
TOTAL = line('（小写）￥113.00', 405, 250)
CODE = line('012345678901', 60, 25)
TITLE = line('增值规普通发票', 220, 30)
ITEM = line('货物或应', 55, 115)
ID = line('纳税人识别号', 40, 68)
PAPER = [SERIAL, WORDS, TOTAL, CODE, TITLE]


def raw(lines):
    return {'_ocr_lines': [asdict(l) for l in lines]}


@pytest.mark.parametrize('lines', [
    PAPER,
    [SERIAL, WORDS, TOTAL, ITEM, ID],
    [SERIAL, WORDS, TOTAL, ITEM, CODE, line('税率', 470, 120)],
    [SERIAL, WORDS, CODE, TITLE, line('￥100.00', 365, 235), line('￥13.00', 500, 235)],
])
def test_layout_recovers_damaged_titles(lines):
    assert route_profile([l.text for l in lines]).reason == 'no_supported_title'
    assert paper_vat_number(lines, SIZE) == '12345678'


@pytest.mark.parametrize('lines', [
    PAPER[1:], [replace(SERIAL, score=.7), *PAPER[1:]], [line(SERIAL.text, 20, 10), *PAPER[1:]],
    PAPER + [SERIAL], PAPER + [replace(ITEM, page=2)], PAPER + [WORDS],
    [SERIAL, WORDS, TOTAL, ID], [SERIAL, WORDS, TOTAL, TITLE], [SERIAL, WORDS, TOTAL, ITEM],
    [SERIAL, WORDS, CODE, TITLE, line('小写', 400, 150)],
    [SERIAL, WORDS, CODE, TITLE, line('￥100.00', 365, 235), line('￥13.00', 370, 235)],
])
def test_no_route_on_weak_or_conflicting_landmarks(lines):
    assert paper_vat_number(lines, SIZE) is None


@pytest.mark.parametrize('title,profile', [
    ('增值税专用发票', 'vat_invoice'), ('出租汽车专用发票', 'taxi_receipt'),
    ('航空运输电子客票行程单', 'air_itinerary'), ('滴滴出行行程单', 'ride_itinerary'),
    ('火车票', 'rail_legacy'), ('电子发票（铁路电子客票）', 'rail_einvoice'),
    ('增值税普通发票 滴滴出行行程单', 'unknown'),
])
def test_recognized_and_conflicting_titles_skip_retry(title, profile):
    first = raw([*PAPER, line(title, 100, 30)])
    with Image.new('RGB', SIZE) as im:
        decision, result = route_page(im, first, None)
    assert result is first and decision.profile == profile
    assert decision.reason != 'vat_paper_layout'


class Retry:
    def __init__(self, lines):
        self.lines = lines

    def recognize(self, images):
        w, h = images[0].size
        assert w > SIZE[0]
        if self.lines is None:
            raise RecognitionError('test')
        return raw([replace(l, bbox=tuple(v * scale for v, scale in
                                         zip(l.bbox, (w / SIZE[0], h / SIZE[1]) * 2)))
                    for l in self.lines])


def test_retry_maps_coordinates_back_to_source():
    first = raw(PAPER)
    extra = line('税额', 490, 119)
    with Image.new('RGB', SIZE) as im:
        decision, result = route_page(im, first, Retry(PAPER + [extra]))
    assert decision.profile == DocumentProfile.VAT
    assert result['_ocr_lines'][-1]['bbox'] == pytest.approx(extra.bbox)
    assert first == raw(PAPER)


@pytest.mark.parametrize('lines', [None, PAPER[1:], [*PAPER[:2], line('小写￥13.00', 405, 250)]])
def test_missing_or_conflicting_retry_keeps_original_reading(lines):
    first = raw(PAPER)
    with Image.new('RGB', SIZE) as im:
        decision, result = route_page(im, first, Retry(lines))
    assert decision.profile == DocumentProfile.VAT and result is first


@pytest.mark.parametrize('lines', [
    [line('No87654321', 480, 25), *PAPER[1:]], PAPER + [TOTAL],
    PAPER + [line('No87654321', 475, 45)],
    PAPER + [line('火车票', 40, 20)],
])
def test_conflicting_identity_on_retry_prevents_routing(lines):
    with Image.new('RGB', SIZE) as im:
        decision, _ = route_page(im, raw(PAPER), Retry(lines))
    assert decision.reason == 'ambiguous_titles' and decision.profile == DocumentProfile.UNKNOWN


def test_layout_disabled_or_multiple_totals_skips_retry():
    with Image.new('RGB', SIZE) as im:
        decision, _ = route_page(im, raw(PAPER), None, allow_paper=False)
        assert decision.profile == DocumentProfile.UNKNOWN
        decision, _ = route_page(im, raw(PAPER + [TOTAL]), None)
        assert decision.profile == DocumentProfile.UNKNOWN


def test_vat_backend_warns_and_does_not_invent_amounts():
    backend = VatOCRBackend.__new__(VatOCRBackend)
    backend.ocr = Retry(PAPER)
    backend.ocr.recognize_crops = lambda crops: [('', 0.) for _ in crops]
    with Image.new('RGB', (1200, 750)) as im:
        result = backend._recognize_once([im])
    assert result['kind'] == 'vat_invoice'
    assert result['tax'] is None and result['amount'] is None
    assert 'vat_layout_recovery' in [i['code'] for i in result['_ocr_issues']]
