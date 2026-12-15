"""Train a small anchor-free detector for four VAT fields, exporting the standard SDK ONNX interface."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from train_detector import FieldDataset
from training_policy import validate_specialist_manifest

FIELDS = ('vat.amount', 'vat.tax', 'vat.total', 'vat.invoice_number')
STRIDE = 4
GRID = 320 // STRIDE
THRESHOLD = .35


def conv(cin, cout, stride=1, kernel=3):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, stride, kernel // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.SiLU())


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(conv(channels, channels), conv(channels, channels))

    def forward(self, x):
        return x + self.layers(x)


class CenterDetector(nn.Module):
    """Use global table context and stride-four features for narrow cells."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(3, 16, 2), conv(16, 24, 2), Residual(24))
        self.middle = nn.Sequential(conv(24, 48, 2), Residual(48))
        self.lower = nn.Sequential(conv(48, 80, 2), Residual(80))
        self.context = nn.Sequential(conv(80, 112, 2), Residual(112), Residual(112))
        self.up16 = nn.Sequential(conv(192, 64), conv(64, 48))
        self.up8 = nn.Sequential(conv(96, 48), conv(48, 32))
        self.up4 = nn.Sequential(conv(56, 40), conv(40, 32))
        self.heat = nn.Sequential(conv(32, 24), nn.Conv2d(24, 4, 1))
        self.shape = nn.Sequential(conv(32, 32), nn.Conv2d(32, 16, 1))
        nn.init.constant_(self.heat[-1].bias, -4.5)

    @staticmethod
    def join(small, skip):
        return torch.cat((F.interpolate(small, scale_factor=2, mode='nearest'), skip), 1)

    def forward(self, images):
        a = self.stem((images - .75) * 3)
        b = self.middle(a)
        c = self.lower(b)
        d = self.context(c)
        x = self.up16(self.join(d, c))
        x = self.up8(self.join(x, b))
        x = self.up4(self.join(x, a))
        return self.heat(x).float(), self.shape(x).float()


def pack(batch):
    """One centre per field. Reject a manifest that mixes multiple invoices."""
    boxes = torch.zeros(len(batch), 4, 4)
    for i, (_, target) in enumerate(batch):
        labels = target['labels'] - 1
        if labels.unique().numel() != len(labels):
            raise ValueError('Duplicate VAT fields in a training image')
        boxes[i, labels] = target['boxes']
    return torch.stack([image for image, _ in batch]), boxes


def gather(geometry, index):
    return geometry.reshape(-1, 4, 4, GRID**2).gather(
        3, index[:, :, None, None].expand(-1, -1, 4, 1)).squeeze(3)


def loss_fn(outputs, boxes):
    heat, geometry = outputs
    size = boxes[:, :, 2:] - boxes[:, :, :2]
    valid = size.amin(2) > 1
    norm = valid.sum().clamp_min(1)
    center = (boxes[:, :, :2] + boxes[:, :, 2:]) / (2 * STRIDE)
    cell = center.floor().clamp(0, GRID - 1)
    axis = torch.arange(GRID, device=boxes.device, dtype=boxes.dtype)
    spread = (size / (6 * STRIDE)).clamp(.85, 3)
    dist = (axis - cell[..., None]) / spread[..., None]
    squared = dist[:, :, 0, None, :].square() + dist[:, :, 1, :, None].square()
    gaussian = torch.exp(-.5 * squared) * valid[:, :, None, None]
    # Suppress ambiguous near-centre negatives. Absent fields have no positive.
    prob = heat.sigmoid()
    positive = F.softplus(-heat) * (1 - prob).square() * (gaussian == 1)
    negative = F.softplus(heat) * prob.square() * (1 - gaussian).pow(4)
    index = (cell[..., 0] + GRID * cell[..., 1]).long()
    target = torch.cat((center - cell - .5, (size.clamp_min(1) / 16).log()), -1)
    error = F.smooth_l1_loss(gather(geometry, index), target, reduction='none', beta=.15)
    return (positive.sum() + negative.sum() + (error * valid[..., None]).sum()) / norm


def decode(outputs):
    heat, geometry = outputs
    scores, index = heat.flatten(2).max(2)
    delta = gather(geometry, index)
    cell = torch.stack((index % GRID, index // GRID), -1).float()
    centers = (cell + .5 + delta[..., :2]) * STRIDE
    half = 8 * torch.exp(delta[..., 2:].clamp(-3, 3))
    return torch.cat((centers - half, centers + half), -1).clamp(0, 320), scores.sigmoid()


class Export(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer('labels', torch.arange(1, 5))

    def forward(self, images):
        boxes, scores = decode(self.model(images))
        return boxes[0], scores[0], self.labels


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    counts = torch.zeros(3, 4, device=device)
    for images, truth in loader:
        truth = truth.to(device)
        boxes, scores = decode(model(images.to(device)))
        intersection = (torch.minimum(boxes[..., 2:], truth[..., 2:]) -
                        torch.maximum(boxes[..., :2], truth[..., :2])).clamp_min(0).prod(-1)
        area = (truth[..., 2:] - truth[..., :2]).prod(-1)
        union = area + (boxes[..., 2:] - boxes[..., :2]).prod(-1) - intersection
        predicted = scores >= THRESHOLD
        hit = predicted & (area > 0) & (intersection >= .5 * union)
        counts[0] += hit.sum(0)
        counts[1] += (area > 0).sum(0)
        counts[2] += (predicted & ~hit).sum(0)
    hits, total, bad = counts.cpu().numpy()
    return dict(macro=float(((hits - .1 * bad) / np.maximum(total, 1)).mean()),
                hits=hits.astype(int).tolist(), total=total.astype(int).tolist(),
                false_positives=bad.astype(int).tolist())


def export(model, example, directory):
    import onnxruntime as ort
    wrapper = Export(model.cpu().eval()).eval()
    path = directory / 'detector.onnx'
    torch.onnx.export(wrapper, example[:1], str(path), input_names=['images'],
                      output_names=['boxes', 'scores', 'labels'], opset_version=17, dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    with torch.no_grad():
        for img in example[:8]:
            actual = session.run(None, {'images': img[None].numpy()})
            for predicted, expected in zip(actual, wrapper(img[None])):
                np.testing.assert_allclose(predicted, expected.numpy(), atol=.002, rtol=1e-4)
    return path.stat().st_size


def train(args):
    seed = 20261119
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = True
    raw = args.dataset.read_bytes()
    data = json.loads(raw)
    validate_specialist_manifest(data)
    if data.get('document_profile') != 'vat_invoice' or tuple(data['fields']) != FIELDS:
        raise ValueError('Expected a dedicated four-field VAT dataset in canonical field order')
    device = torch.device(args.device)
    loaders = {}
    for split in ('train', 'val'):
        dataset = FieldDataset(args.dataset.parent, data, split, vat_photos=True)
        loaders[split] = DataLoader(dataset, batch_size=args.batch_size, shuffle=split == 'train',
                                    collate_fn=pack, num_workers=args.workers, pin_memory=device.type == 'cuda',
                                    persistent_workers=args.workers > 0)
    model = CenterDetector().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.002, pct_start=.1,
                steps_per_epoch=len(loaders['train']), epochs=args.epochs)
    best, history = -float('inf'), []
    digest = hashlib.sha256(raw).hexdigest()
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for images, boxes in loaders['train']:
            optimizer.zero_grad(set_to_none=True)
            images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda' and torch.cuda.is_bf16_supported()):
                outputs = model(images)
            loss = loss_fn(outputs, boxes.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            losses.append(loss.detach())
        result = validate(model, loaders['val'], device)
        result.update(epoch=epoch, loss=float(torch.stack(losses).mean()))
        if result['macro'] > best:
            best = result['macro']
            torch.save(dict(epoch=epoch, fields=FIELDS, state_dict=model.state_dict(), dataset_sha256=digest),
                       args.output / 'best.pt')
        history.append(result)
        (args.output / 'history.json').write_text(json.dumps(history))
        print(json.dumps(result), flush=True)
    elapsed = time.perf_counter() - started
    selected = torch.load(args.output / 'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(selected['state_dict'])
    size = export(model, next(iter(loaders['val']))[0], args.output)
    metadata = dict(architecture='vat_center_stride4', fields=FIELDS, document_profile='vat_invoice',
                    input_size=320, score_threshold=THRESHOLD, parameters=sum(p.numel() for p in model.parameters()),
                    epochs=args.epochs, selected_epoch=selected['epoch'], dataset_sha256=digest,
                    training_seconds=round(elapsed, 3), best_validation_score=best, seed=seed,
                    batch_size=args.batch_size, data_counts=data['counts'], onnx_bytes=size,
                    selection_metric='macro_top1_iou50_minus_0.1_false_positives', onnx_cpu_validation='pass',
                    training_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    augmentation_sha256=hashlib.sha256(Path(__file__).with_name('vat_augmentation.py').read_bytes()).hexdigest())
    (args.output / 'model.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--epochs', type=int, default=140)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if '.private' not in args.output.resolve().parts:
        parser.error('Private checkpoint output required')
    if args.epochs <= 0 or args.batch_size < 2 or args.workers < 0:
        parser.error('Invalid training parameters')
    args.output.mkdir(parents=True, exist_ok=False)
    train(args)
