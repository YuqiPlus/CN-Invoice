"""Synthetic legacy VAT forms with unembedded CJK fonts and separate baselines."""
import io
from decimal import Decimal

import pytest
from pypdf import PageObject, PdfWriter
from pypdf.generic import ArrayObject, DecodedStreamObject, DictionaryObject, NameObject, NumberObject, TextStringObject

from cninvoice import InvoiceKind, InvoiceReader, Source, documents
from cninvoice.parsers import has_exempt_tax_marker, parse_text


def _dict(**fields):
    return DictionaryObject({
        NameObject("/" + key): NameObject("/" + value) if isinstance(value, str) else value
        for key, value in fields.items()
    })


def _form(*, total="114.48", extra=(), hidden=False, digital=False):
    # The amounts precede the headings in stream order. No font file or custom
    # ToUnicode is needed: PDFium can map the standard Adobe GB1 character set.
    words = [
        (345, 127, "￥111.02"), (510, 127, "￥3.46"), (490, 110, "￥" + total),
        (415, 338, "发票代码：123456789012"), (205, 320, "增值税电子普通发票"),
        (430, 318, "发票号码：00000012"), (20, 270, "纳税人识别号："),
        (40, 130, "合计"), (32, 112, "价税合计（大写）"),
        (140, 110, "壹佰壹拾肆元肆角捌分"), (420, 110, "（小写）"), *extra,
    ]
    if digital:
        words[3:6] = [(180, 320, "电子发票（普通发票）"), (320, 318, "发票号码：00000000000000000012")]
    writer = PdfWriter()
    page = writer.add_blank_page(width=600, height=360)
    info = _dict(Registry=TextStringObject("Adobe"), Ordering=TextStringObject("GB1"), Supplement=NumberObject(4))
    descendant = _dict(Type="Font", Subtype="CIDFontType0", BaseFont="STSong-Light", CIDSystemInfo=info)
    font = _dict(Type="Font", Subtype="Type0", BaseFont="STSong-Light", Encoding="UniGB-UCS2-H",
                 DescendantFonts=ArrayObject([descendant]))
    page[NameObject("/Resources")] = _dict(Font=_dict(F0=font))
    stream = DecodedStreamObject()
    stream.set_data("\n".join(
        f"BT /F0 10 Tf {3 if hidden else 0} Tr {x} {y} Td <{s.encode('utf-16-be').hex()}> Tj ET"
        for x, y, s in words
    ).encode("ascii"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


@pytest.mark.parametrize("primary", ["", "发票代码:123456789012\n发票号码:增值税电子普通发票00000012"])
def test_pdf_rebuilds_printed_rows_without_ocr(monkeypatch, primary):
    monkeypatch.setattr(PageObject, "extract_text", lambda *args, **kwargs: primary)
    result = InvoiceReader(include_raw_text=True).read(_form())
    assert result.kind == InvoiceKind.VAT and result.invoice_type == "增值税电子普通发票"
    assert result.invoice_code == "123456789012" and result.invoice_number == "00000012"
    assert (result.amount, result.tax, result.total) == (Decimal("111.02"), Decimal("3.46"), Decimal("114.48"))
    assert result.sources["total"].source == Source.PDF_TEXT and result.sources["total"].page == 1
    assert "114.48" in result.raw_text and not result.issues


def test_pdf_rebuilds_digital_vat_when_primary_font_decoding_fails(monkeypatch):
    monkeypatch.setattr(PageObject, "extract_text", lambda *args, **kwargs: "\ufffd" * 12)
    result = InvoiceReader().read(_form(digital=True))
    assert result.invoice_number == "00000000000000000012" and result.invoice_code is None
    assert result.total == Decimal("114.48") and result.sources["total"].source == Source.PDF_TEXT


@pytest.mark.parametrize("kwargs", [
    {"extra": [(30, 50, "发票号码：00000013")]},
    {"extra": [(30, 50, "价税合计（小写）￥42.00")]},
    {"total": "11448"},
    {"total": ""},
])
def test_pdf_does_not_rescue_ambiguous_or_incomplete_rows(monkeypatch, kwargs):
    monkeypatch.setattr(PageObject, "extract_text", lambda *args, **kwargs: "")
    result = InvoiceReader(ocr="never").read(_form(**kwargs))
    assert result.invoice_number is None and result.total is None


def test_pdf_keeps_conflicting_primary_number(monkeypatch):
    monkeypatch.setattr(PageObject, "extract_text", lambda *args, **kwargs: "发票号码:00000013")
    result = InvoiceReader(ocr="never").read(_form())
    assert result.invoice_number == "00000013" and result.total is None


def test_pdf_does_not_rescue_an_invisible_layer(monkeypatch):
    import pypdfium2.raw as raw

    if not hasattr(raw, "FPDFText_GetTextObject"):
        pytest.skip("Older PDFium lacks per-character render modes")
    monkeypatch.setattr(PageObject, "extract_text", lambda *args, **kwargs: "")
    assert InvoiceReader(ocr="never").read(_form(hidden=True)).total is None


def test_legacy_title_requires_vat_table_if_title_omits_tax_type():
    heading = "发票代码：123456789012\n电子普通发票\n发票号码：00000012"
    assert parse_text(heading, Source.PDF_TEXT).kind == InvoiceKind.UNKNOWN
    assert parse_text(heading + "\n纳税人识别号：\n价税合计（小写）￥1.00", Source.PDF_TEXT).kind == InvoiceKind.VAT


@pytest.mark.parametrize("tax", ["***", "*", "免税", "不征税"])
def test_exemption_requires_a_single_unambiguous_summary(tax):
    row = "合 计 ￥ -11.23  " + tax
    assert has_exempt_tax_marker(row)
    assert not has_exempt_tax_marker(row + "\n合计 ¥12.30 ¥0.00")
    assert not has_exempt_tax_marker("明细 " + row)
    assert not has_exempt_tax_marker("合计 ￥11.23\n" + tax)


def test_pdf_renders_landscape_form_with_legible_punctuation():
    doc = documents.load(_form(), max_bytes=1_000_000, max_pages=1)
    image, = documents.render(doc, 1)
    with image:
        assert image.size == (1800, 1080) and image.mode == "RGB"
