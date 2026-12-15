import sys

import pytest
from PIL import Image, ImageDraw

from cninvoice.vat_photo import prepare_vat_photo


def _invoice():
    page = Image.new("RGB", (1250, 840), "white")
    draw = ImageDraw.Draw(page)
    for y in (205, 311, 530, 574, 682):
        draw.line((110, y, 1140, y), fill="#935a55", width=3)
    for x in (110, 1140):
        draw.line((x, 205, x, 682), fill="#935a55", width=3)
    for x in (305, 460, 631, 748, 917, 1020):
        draw.line((x, 311, x, 530), fill="#935a55", width=2)
    draw.rectangle((876, 540, 890, 555), fill="black")
    return page


@pytest.mark.parametrize("module", ["cv2", "numpy"])
def test_photo_is_optional(monkeypatch, module):
    monkeypatch.setitem(sys.modules, module, None)
    assert prepare_vat_photo(_invoice()) is None


def test_no_photo_for_invalid_input_or_missing_table():
    assert prepare_vat_photo(None) is None
    assert prepare_vat_photo(Image.new("L", (120, 80))) is None
    assert prepare_vat_photo(Image.new("RGB", (700, 600), "gray")) is None
    page = Image.new("L", (800, 600), 255)
    ImageDraw.Draw(page).rectangle((40, 30, 780, 590), outline=0, width=2)
    assert prepare_vat_photo(page) is None
    page.close()
    assert prepare_vat_photo(page) is None


@pytest.mark.parametrize("angle", [31, 90, 180, -145])
def test_rotation_uses_the_narrow_total_row_to_find_the_bottom(angle):
    pytest.importorskip("cv2")
    photo = _invoice().rotate(angle, expand=True, fillcolor="white")
    result = prepare_vat_photo(photo)
    assert result is not None
    w, h = result.image.size
    assert w > h
    # The square in the narrow row stays at lower right after upside-down input.
    patch = result.image.crop((.68*w, .69*h, .73*w, .74*h))
    assert patch.convert("L").getextrema()[0] < 50


def test_perspective_shadow_and_coordinates():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    page = _invoice()
    brightness = np.linspace(.45, 1., page.width)[None, :, None]
    source = (np.asarray(page) * brightness).astype(np.uint8)
    original = np.float32([[110, 205], [1140, 205], [1140, 682], [110, 682]])
    target = np.float32([[90, 390], [1154, 122], [1314, 612], [220, 903]])
    matrix = cv2.getPerspectiveTransform(original, target)
    photo = Image.fromarray(cv2.warpPerspective(
        source, matrix, (1430, 1200), borderValue=(185, 185, 185)))
    before = photo.tobytes()
    result = prepare_vat_photo(photo)
    assert result is not None
    assert photo.tobytes() == before
    assert result.image.mode == "RGB"
    w, h = result.image.size
    # Left and right paper now have similar brightness despite the gradient.
    assert min(result.image.getpixel((round(w*x), round(h*.33)))[0] for x in (.15, .8)) > 230
    # The leftmost / rightmost coordinates come from different diagonals.
    box = result.map_bbox((.09*w, .267*h, .91*w, .887*h))
    assert box == pytest.approx((90, 122, 1314, 903), abs=16.)
    x1, y1, x2, y2 = result.map_bbox((0, 0, w, h))
    assert 0 <= x1 < x2 <= photo.width
    assert 0 <= y1 < y2 <= photo.height
