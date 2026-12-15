from __future__ import annotations

import json
import re
import statistics
import threading
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Sequence

from PIL import Image

from ._financial import financial_amount as _financial_amount
from ._merge import issue, put
from ._vat_verify import multiple_vat_documents, read_checked
from .errors import RecognitionError
from .models import AirJourney, Evidence, Invoice, InvoiceKind, RailJourney, Source, decimal_value
from .ocr import OCRLine, RapidOCRBackend
from .parsers import parse_date
from .profiles import DocumentProfile
from ._vat_route import note_layout, route_page
from .vat_anchors import anchored_vat_fields
from .vat_retry import ReadCrops, retry_vat_lines


@dataclass(frozen=True)
class FieldDetection:
    field: str
    bbox: tuple[float, float, float, float]
    score: float
    page: int = 1


def _overlap(box, line):
    x1,y1,x2,y2=box
    a,b,c,d=line.bbox
    intersection=max(0,min(x2,c)-max(x1,a))*max(0,min(y2,d)-max(y1,b))
    return intersection/max(1,(c-a)*(d-b))


def _values(field, line):
    text=line.compact.replace('−','-').replace('－','-')
    if field.rsplit('.', 1)[-1] in {'amount', 'tax', 'total', 'fare'}:
        text=text.replace('·','.')
        values=[]
        for token in re.findall(r'(?<![\d.,])-?\d[\d,]*\.\d{1,2}(?![\d.,])',text):
            try:values.append(str(decimal_value(token)))
            except ValueError:pass
        for token in re.findall(r'负?[零壹贰叁肆伍陆柒捌玖拾佰仟万亿]+[元圆](?:[零壹贰叁肆伍陆柒捌玖]角)?(?:零?[壹贰叁肆伍陆柒捌玖]分)?[整正]?',text):
            value=_financial_amount(token)
            if value is not None:values.append(value)
        # VAT forms print monetary cells with cents. An OCR integer can be
        # exactly 100 times the printed amount, even when all three add up.
        if field.startswith('vat.'):
            return values
        # Whole-line integers occur on quota/toll receipts. Require a short
        # number or an explicit currency marker; never pick digits out of IDs.
        integer=re.fullmatch(r'-?(?:0|[1-9]\d{0,4})',text)
        currency=re.fullmatch(r'(?:金额|总金额|价税合计|合计|票价)?[:：]?(?:(?:人民币|RMB|CNY|[¥￥])[:：]?)?(-?(?:0|[1-9]\d{0,8}))(?:[元圆](?:整|正)?)?',text,flags=re.I)
        if integer or (currency and re.search(r'人民币|RMB|CNY|[¥￥元圆]',text,flags=re.I)):
            try:values.append(str(decimal_value(integer.group() if integer else currency.group(1))))
            except ValueError:pass
        return values
    if field in {'vat.invoice_number','rail.invoice_number'}:
        match=re.fullmatch(r'(?:发票号码[:：]?|No[:：]?)?(\d{8}|\d{20})',text,flags=re.I)
        return [match.group(1)] if match else []
    if field in {'taxi.invoice_number', 'other.invoice_number'}:
        match=re.fullmatch(r'(?:发票号码[:：]?|票据号[:：]?|No[:：]?)?(\d{6,30})',text,flags=re.I)
        return [match.group(1)] if match else []
    if field=='air.ticket_number':
        match=re.fullmatch(r'(?:电子客票号码[:：]?|客票号[:：]?|票号[:：]?)?(\d{3}-?\d{10})',text)
        return [match.group(1)] if match else []
    if field=='air.passenger_name':
        return [text] if re.fullmatch(r'[\u4e00-\u9fff·]{2,15}|[A-Z/ .-]{3,60}',text) else []
    if field=='rail.ticket_number':
        return [text] if re.fullmatch(r'[A-Z0-9]{6,30}',text) else []
    if field in {'rail.departure_station','rail.arrival_station'}:
        return [text] if re.fullmatch(r'[\u4e00-\u9fff]{1,12}站?',text) else []
    if field=='rail.train_number':
        return [text] if re.fullmatch(r'[GDKTZCSY]?\d{1,5}',text) else []
    if field=='rail.departure':
        match=re.search(r'(\d{4}年\d{1,2}月\d{1,2}日)(\d{1,2}:\d{2})',text)
        if match:
            try:return [parse_date(match.group(1))+'T'+match.group(2).zfill(5)]
            except ValueError:pass
        return []
    if field=='rail.seat_class':
        match=re.fullmatch(r'(?:新空调)?(二等座|一等座|特等座|商务座|硬座|软座|硬卧|软卧|无座)',text)
        return [match.group(1)] if match else []
    if field=='rail.passenger_name':
        return [text] if re.fullmatch(r'[\u4e00-\u9fff·]{2,10}',text) else []
    return []


def _ocr_payload(invoice, proof):
    payload=invoice.model_dump(mode='json',exclude={'sources','issues','status','needs_review','raw_text'})
    payload['_ocr_evidence']={key:entry.model_dump(mode='json') for key,entry in proof.items()}
    payload['_ocr_issues']=[entry.model_dump(mode='json') for entry in invoice.issues]
    return payload


def _check_vat_quality(invoice: Invoice, proof: dict[str, Evidence], lines: Sequence[OCRLine],
                       recoveries: dict[str, str]) -> None:
    # A single low score in an otherwise legible page need not mean degradation.
    if len(lines) < 10 or statistics.median(x.score for x in lines) >= .90:
        return
    issue(invoice, 'vat_low_confidence', '票面文字识别置信度偏低，请核对金额和号码或提供清晰原件')
    if (invoice.amount is not None and invoice.tax is not None
            and invoice.amount + invoice.tax == invoice.total):
        return
    for field in ('amount', 'tax', 'total'):
        evidence = proof.get(field)
        if evidence is None or evidence.score is None or evidence.score >= .90:
            continue
        # A gross amount includes a wider label. Its line score can
        # be depressed by the label even with an intact currency token.
        if (field == 'total' and evidence.score >= .80
                and re.search(r'[¥￥]-?\d[\d,]*\.\d{2}$', evidence.text or '')):
            continue
        setattr(invoice, field, None)
        invoice.sources.pop(field, None)
        proof.pop(field)
        recoveries.pop(field, None)
        invoice.issues = [i for i in invoice.issues
                          if not (i.code == 'vat_label_recovery' and i.field == field)]
        issue(invoice, 'vat_value_uncertain', '票面金额不清晰，无法交叉核对，已留空', field)


def _apply_vat(invoice: Invoice, proof: dict[str, Evidence], lines: Sequence[OCRLine],
               retry: tuple[Image.Image, ReadCrops] | None, *, detector: bool) -> dict[str, str]:
    recoveries = {}
    anchors, conflicts = anchored_vat_fields(lines, _values)
    if retry is not None:
        missing = {f for f in ('amount', 'tax', 'total') if getattr(invoice, f) is None}
        missing.difference_update(anchors.keys() | conflicts)
        missing.difference_update(i.field.removeprefix('vat.') for i in invoice.issues
                                  if i.code == 'vision_field_ambiguous' and i.field)
        if missing:
            image, read_crops = retry
            revised = retry_vat_lines(image, lines, missing, read_crops)
            if revised != list(lines):
                extra, uncertain = anchored_vat_fields(revised, _values)
                conflicts.update(uncertain & missing)
                anchors.update({f: value for f, value in extra.items() if f in missing})
    for field in sorted(conflicts):
        issue(invoice, 'vat_label_conflict', '同一票面标签对应多个不同值，请核对原图', field)
    for field, anchor in anchors.items():
        current = getattr(invoice, field)
        if current is not None:
            expected = anchor.value if field == 'invoice_number' else decimal_value(anchor.value)
            if current != expected:
                issue(invoice, 'vat_label_conflict', '定位区域读值与明确字段标签不一致，保留原值供核对', field)
            continue
        put(invoice, 'kind', InvoiceKind.VAT, Source.OCR)
        put(invoice, field, anchor.value, Source.OCR, anchor.line.page)
        proof[field] = Evidence(source=Source.OCR, page=anchor.line.page, text=anchor.line.text,
                                bbox=anchor.line.bbox, score=anchor.line.score)
        recoveries[field] = anchor.basis
        if not detector:
            continue
        invoice.issues = [entry for entry in invoice.issues if not
            (entry.field in (field, 'vat.' + field) and entry.code == 'vision_field_unreadable')]
        issue(invoice, 'vat_label_recovery', '已按明确票面标签补读字段，请核对原文', field)

    _check_vat_quality(invoice, proof, lines, recoveries)
    return recoveries


def _retry_stamped_total(payload: dict, image: Image.Image, ocr: RapidOCRBackend) -> None:
    """A red stamp can obscure black digits. Read the same page once in red."""
    if (payload.get('kind') != InvoiceKind.VAT or payload.get('total') is not None
            or payload.get('document_count', 1) != 1 or 'R' not in image.getbands()
            or any(payload.get(k) is None for k in ('invoice_number', 'amount', 'tax'))):
        return
    blocked = {'vat_label_conflict', 'vision_field_ambiguous', 'vat_low_confidence'}
    if any(item['code'] in blocked for item in payload['_ocr_issues']):
        return
    try:
        with image.getchannel('R') as red:
            raw = ocr.recognize([red])['_ocr_lines']
    except RecognitionError:
        return
    lines = [OCRLine(**entry) for entry in raw]
    if multiple_vat_documents(lines):
        return
    anchors, conflicts = anchored_vat_fields(lines, _values)
    total = anchors.get('total')
    if (conflicts or not total or total.line.score < .90 or '小写' not in total.line.compact
            or 'invoice_number' not in anchors or anchors['invoice_number'].value != payload['invoice_number']):
        return
    for field in ('amount', 'tax'):
        if field not in anchors or decimal_value(anchors[field].value) != decimal_value(payload[field]):
            return
    # The sum checks the independently read total. It never supplies a value.
    if decimal_value(payload['amount']) + decimal_value(payload['tax']) != decimal_value(total.value):
        return
    payload['total'] = total.value
    payload['_ocr_evidence']['total'] = Evidence(
        source=Source.OCR, page=total.line.page, text=total.line.text,
        bbox=total.line.bbox, score=total.line.score).model_dump(mode='json')
    payload['_ocr_issues'] = [item for item in payload['_ocr_issues'] if not
                              (item['code'] == 'vision_field_unreadable' and item['field'] == 'vat.total')]
    payload['_ocr_issues'].append(dict(code='vat_stamp_recovery', field='total',
                                       message='从红色通道补读了小写价税合计，请对照原图复核'))


class VatOCRBackend:
    """Local single-invoice recognition using the VAT layout and packaged OCR."""

    source = Source.OCR

    def __init__(self, ocr_model_dir: str | Path | None = None):
        if ocr_model_dir is None:
            from importlib.util import find_spec
            spec = find_spec('rapidocr')
            if not spec or not spec.origin:
                raise RecognitionError('Install cninvoice[ocr] to read VAT invoice images')
            ocr_model_dir = Path(spec.origin).parent / 'models'
            if not all((ocr_model_dir / name).is_file() for name in RapidOCRBackend.MODEL_FILES):
                raise RecognitionError('RapidOCR models are missing. Set ocr_model_dir to the local PP-OCRv6 files')
        self.ocr = RapidOCRBackend(ocr_model_dir)

    def recognize(self, images: Sequence[Image.Image]) -> dict:
        return read_checked(images, self._recognize_once, allow_unknown=True)

    def _recognize_once(self, images: Sequence[Image.Image]) -> dict:
        if len(images) != 1:
            raise RecognitionError('VAT image recognition requires a single page')
        decision, baseline = route_page(images[0], self.ocr.recognize(images), self.ocr)
        raw = baseline['_ocr_lines']
        lines = [OCRLine(**entry) for entry in raw]
        invoice = Invoice()
        proof = {}
        if decision.profile != DocumentProfile.VAT:
            issue(invoice, 'vat_unsupported_document', '未确认单张增值税发票的标题或表格，请核对原件')
        elif multiple_vat_documents(lines):
            return {'document_count': 2}
        else:
            put(invoice, 'kind', InvoiceKind.VAT, Source.OCR)
            _apply_vat(invoice, proof, lines, (images[0], self.ocr.recognize_crops), detector=False)
        result = dict(_ocr_payload(invoice, proof), _ocr_lines=raw)
        note_layout(result, decision)
        _retry_stamped_total(result, images[0], self.ocr)
        return result


def extract_detected_fields(detections: Sequence[FieldDetection], lines: Sequence[OCRLine], *,
                             score_threshold: float = .35, known_kind: str | None = None,
                             trained_fields: Sequence[str] | None = None,
                             retry: tuple[Image.Image, ReadCrops] | None = None) -> dict:
    """Read only literal OCR values inside learned regions. No arithmetic completion."""
    invoice=Invoice();proof={}
    usable=[d for d in detections if d.score>=score_threshold]
    kinds={'vat':InvoiceKind.VAT,'rail':InvoiceKind.RAIL,'air':InvoiceKind.AIR,'ride':InvoiceKind.RIDE,
           'taxi':InvoiceKind.TAXI,'other':InvoiceKind.OTHER}
    trained={field.split('.')[0] for field in (trained_fields or [d.field for d in detections])}|{'vat','rail'}
    strengths={prefix:sum(max([d.score for d in usable if d.field==field],default=0)
                          for field in {d.field for d in usable if d.field.startswith(prefix+'.')}) for prefix in kinds if prefix in trained}
    if known_kind==InvoiceKind.AIR and 'air' not in trained:
        put(invoice,'kind',InvoiceKind.AIR,Source.OCR)
        issue(invoice,'vision_kind_unsupported','当前视觉模型尚未训练航空行程单字段')
    else:
        forced=next((key for key,value in kinds.items() if value==known_kind and key!='other'),None)
        prefix=forced if forced in strengths else max(strengths,key=strengths.get)
        if strengths[prefix]>0:
            put(invoice,'kind',kinds[prefix],Source.OCR)
            if prefix=='rail':invoice.rail=RailJourney()
            if prefix=='air':invoice.air=AirJourney()
            for field in sorted({d.field for d in usable if d.field.startswith(prefix+'.')}):
                regions=sorted([d for d in usable if d.field==field],key=lambda d:d.score,reverse=True)
                region=regions[0]
                candidates=[]
                x1,y1,x2,y2=region.bbox;margin=max(2,(y2-y1)*.12)
                box=(x1-margin,y1-margin,x2+margin,y2+margin)
                for line in lines:
                    if line.page!=region.page or _overlap(box,line)<.5:continue
                    candidates.extend((value,line) for value in _values(field,line))
                distinct={value for value,line in candidates}
                if len(distinct)!=1:
                    issue(invoice,'vision_field_unreadable' if not distinct else 'vision_field_ambiguous',
                          '已定位字段区域，但没有读到唯一的票面值，请核对原图',field)
                    continue
                value,line=max(candidates,key=lambda pair:_overlap(box,pair[1])*pair[1].score)
                evidence=Evidence(source=Source.OCR,page=line.page,text=line.text,bbox=line.bbox,score=line.score)
                if field=='rail.departure':
                    day,clock=value.split('T')
                    for name,val in [('rail.departure_date',day),('rail.departure_time',clock)]:
                        put(invoice,name,val,Source.OCR,line.page);proof[name]=evidence
                else:
                    common=field.rsplit('.',1)[-1]
                    name=common if prefix in {'vat','taxi','other','ride'} or common in {'amount','tax','total','invoice_number'} else field
                    put(invoice,name,value,Source.OCR,line.page);proof[name]=evidence
        else:issue(invoice,'vision_no_fields','当前模型未定位到可用字段，未猜测票据内容')
    recoveries={}
    if invoice.kind==InvoiceKind.VAT or known_kind==InvoiceKind.VAT:
        recoveries = _apply_vat(invoice, proof, lines, retry, detector=True)
    if len({d.page for d in usable})>1:
        issue(invoice,'vision_multiple_pages','视觉结果涉及多个页面，请人工核对票据范围')
    payload = _ocr_payload(invoice, proof)
    payload['_vision_detections']=[dict(field=d.field,bbox=d.bbox,score=d.score,page=d.page) for d in usable]
    payload['_vision_anchor_recoveries']=recoveries
    return payload


class FieldVisionBackend:
    """Dedicated ONNX detector + local OCR. Neither Torch nor a large model is loaded."""
    source=Source.OCR

    def __init__(self,model_dir: str|Path,ocr_model_dir: str|Path,*,threads: int=4,
                 ocr_backend: RapidOCRBackend|None=None):
        self.model_dir=Path(model_dir)
        if not (self.model_dir/'detector.onnx').is_file() or not (self.model_dir/'model.json').is_file():
            raise RecognitionError('Explicit local detector.onnx and model.json are required; no models were downloaded')
        self.metadata=json.loads((self.model_dir/'model.json').read_text())
        if not self.metadata.get('fields') or self.metadata.get('input_size')!=320:
            raise RecognitionError('Unsupported visual model metadata')
        if not 1<=threads<=64:raise ValueError('threads must be between 1 and 64')
        self.ocr=ocr_backend if ocr_backend is not None else RapidOCRBackend(ocr_model_dir,threads=threads)
        self.threads=threads;self._session=None;self._lock=threading.Lock()

    def recognize(self, images: Sequence[Image.Image]) -> dict:
        return read_checked(images, self._recognize_once)

    def _recognize_once(self, images: Sequence[Image.Image]) -> dict:
        if len(images)!=1:raise RecognitionError('The pilot field detector currently requires one page')
        return self.recognize_with_ocr(images,self.ocr.recognize(images))

    def recognize_with_ocr(self,images: Sequence[Image.Image],baseline: dict,*,known_kind: str|None=None) -> dict:
        """Reuse the routing OCR pass; never run OCR once per specialist."""
        if len(images)!=1:raise RecognitionError('The pilot field detector currently requires one page')
        with self._lock:
            try:
                import numpy as np
                import onnxruntime as ort
                if self._session is None:
                    options=ort.SessionOptions();options.intra_op_num_threads=self.threads;options.inter_op_num_threads=1
                    self._session=ort.InferenceSession(str(self.model_dir/'detector.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
                lines=[OCRLine(entry['text'],tuple(entry['bbox']),entry['score'],entry['page']) for entry in baseline['_ocr_lines']]
                detections=[]
                for page,image in enumerate(images,1):
                    resized=image.convert('RGB').resize((320,320),Image.Resampling.BILINEAR)
                    array=np.asarray(resized,dtype=np.float32).transpose(2,0,1)[None]/255
                    resized.close()
                    boxes,scores,labels=self._session.run(None,{'images':array})
                    for box,score,label in zip(boxes,scores,labels):
                        if not 1<=int(label)<=len(self.metadata['fields']):continue
                        x1,y1,x2,y2=map(float,box)
                        detections.append(FieldDetection(self.metadata['fields'][int(label)-1],
                            (x1*image.width/320,y1*image.height/320,x2*image.width/320,y2*image.height/320),float(score),page))
                result=extract_detected_fields(detections,lines,score_threshold=self.metadata.get('score_threshold',.35),
                    known_kind=known_kind or baseline.get('kind'),trained_fields=self.metadata['fields'],
                    retry=(images[0], self.ocr.recognize_crops) if isinstance(self.ocr, RapidOCRBackend) else None)
                if result.get('kind') == InvoiceKind.VAT and multiple_vat_documents(lines):
                    result['document_count'] = 2
                result['_ocr_issues'].extend(entry for entry in baseline.get('_ocr_issues',[])
                                             if entry.get('code')=='invalid_date')
                result['_ocr_lines']=baseline['_ocr_lines']
                if isinstance(self.ocr, RapidOCRBackend):
                    _retry_stamped_total(result, images[0], self.ocr)
                return result
            except RecognitionError:raise
            except Exception:
                raise RecognitionError('Local field vision failed; check optional dependencies and model files') from None
