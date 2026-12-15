"""Train and export a small CTC text reader for cropped RMB amounts."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from training.amount_samples import ALPHABET, HEIGHT, WIDTH, AmountSamples, degrade, prepare


def conv(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(cout), nn.SiLU())


class AmountNet(nn.Module):
    """A left-to-right sequence of 56 character distributions, including CTC blank."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv(1, 24), nn.MaxPool2d(2), conv(24, 32), nn.MaxPool2d(2),
            conv(32, 48), conv(48, 64, (2, 1)), conv(64, 64),
            conv(64, 96, (2, 1)), conv(96, 96), conv(96, 128, (2, 1)),
        )
        self.readout = nn.Sequential(
            nn.Conv1d(128, 128, 3, padding=1, bias=False), nn.BatchNorm1d(128),
            nn.SiLU(), nn.Conv1d(128, 1 + len(ALPHABET), 1),
        )

    def forward(self, image):
        return self.readout(self.features(image).squeeze(2)).transpose(1, 2)


def load_data(path):
    groups = {'train': [], 'val': []}
    seen = {}
    for row in json.loads(path.read_text()):
        split = row['split']
        if seen.setdefault(row['row'], split) != split:
            raise ValueError('Same invoice in training and validation')
        image = cv2.imread(str(path.parent / row['file']), cv2.IMREAD_GRAYSCALE)
        text = row.get('visible') or row['value']
        if image is None or not text or len(text) > 24 or set(text) - set(ALPHABET):
            raise ValueError('Invalid labelled crop')
        groups[split].append((image, text))
    if not all(groups.values()):
        raise ValueError('Provide separate training and validation images')
    return groups


class Stream(Dataset):
    def __init__(self, data, samples, args):
        self.data, self.samples, self.args = data, samples, args

    def __len__(self):
        return self.args.steps * self.args.batch

    def __getitem__(self, idx):
        rng = random.Random(self.args.seed + idx)
        easy = idx < self.args.batch * 350
        if rng.random() < self.args.real_fraction:
            image, target = rng.choice(self.data)
        else:
            image, target = self.samples.draw(rng, negative_probability=self.args.negative_probability)
        pixels = prepare(degrade(image, rng, easy, paper=self.args.paper, tiny=self.args.tiny,
                                 stamp_probability=self.args.stamp_probability))
        labels = np.zeros(24, dtype=np.int64)
        labels[:len(target)] = [ALPHABET.index(c) + 1 for c in target]
        return pixels[None], labels, len(target)


def greedy(logits):
    texts = []
    for row in logits.argmax(-1):
        last, text = 0, ''
        for c in row:
            if c != last and c:
                text += ALPHABET[c - 1]
            last = c
        texts.append(text)
    return texts


def comparison(text):
    return text.replace('¥', '').replace(',', '')


@torch.no_grad()
def validate(model, batch, device):
    images, targets = batch
    outputs = torch.cat([model(x.to(device)) for x in images.split(128)])
    preds = greedy(outputs.cpu().numpy())
    return dict(exact=sum(a == b for a, b in zip(preds, targets)),
                numeric=sum(comparison(a) == comparison(b) for a, b in zip(preds, targets)),
                count=len(targets))


def make_batch(rows):
    return (torch.from_numpy(np.stack([prepare(x) for x, _ in rows])[:, None]),
            [y for _, y in rows])


def export(model, directory, probe):
    import onnxruntime as ort
    model.cpu().eval()
    path = directory / 'amount.onnx'
    torch.onnx.export(model, probe[:2], str(path), input_names=['images'], output_names=['logits'],
                      dynamic_axes={'images': {0: 'batch'}, 'logits': {0: 'batch'}},
                      opset_version=17, dynamo=False)
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    got = session.run(None, {'images': probe.numpy()})[0]
    with torch.no_grad():
        reference = model(probe).numpy()
    np.testing.assert_allclose(got, reference, atol=.001, rtol=.001)
    if greedy(got) != greedy(reference):
        raise RuntimeError('ONNX and PyTorch disagree')
    meta = dict(format='cninvoice-amount-ctc-v1', alphabet=ALPHABET, height=HEIGHT, width=WIDTH)
    (directory / 'amount.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--paper', action='store_true')
    p.add_argument('--tiny', action='store_true')
    p.add_argument('--negative-probability', type=float, default=.17,
                   help='Probability of a minus sign on synthetic training amounts')
    p.add_argument('--stamp-probability', type=float, default=0.,
                   help='Probability of overlapping ink after the initial warm-up')
    p.add_argument('--init', type=Path)
    p.add_argument('--lr', type=float, default=.0025)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--font', action='append', type=Path, required=True)
    p.add_argument('--seed', type=int, default=20261212)
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--batch', type=int, default=96)
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--real-fraction', type=float, default=.24)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    if args.steps < 1 or args.batch < 1 or args.workers < 0 or args.lr <= 0:
        p.error('Require positive steps, batch and lr, and non-negative workers')
    for option in ('real_fraction', 'negative_probability', 'stamp_probability'):
        if not 0 <= getattr(args, option) <= 1:
            p.error(option.replace('_', '-') + ' must be between 0 and 1')
    if args.output.exists() and any(args.output.iterdir()):
        p.error('Select a new or empty output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    groups = load_data(args.manifest)
    samples = AmountSamples(args.font)
    rng = random.Random(args.seed + 10**9)
    syn = []
    for _ in range(800):
        im, target = samples.draw(rng)
        syn.append((degrade(im, rng), target))
    valid = make_batch(groups['val'])
    stress = make_batch(syn)
    stream = Stream(groups['train'], samples, args)
    gpu = args.device.startswith('cuda')
    loader = DataLoader(stream, batch_size=args.batch, num_workers=args.workers, pin_memory=gpu)
    model = AmountNet().to(args.device, memory_format=torch.channels_last)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True))
    criterion = nn.CTCLoss(blank=0, reduction='sum', zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, args.lr, total_steps=args.steps, pct_start=.1 if args.steps > 10 else .15,
        cycle_momentum=False)
    inp = torch.full((args.batch,), WIDTH // 4, dtype=torch.long)
    start = time.perf_counter()
    best = (-1, -1)
    history = []
    for step, (pixels, target, lengths) in enumerate(loader, 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=gpu):
            logits = model(pixels.to(args.device, non_blocking=True))
        lp = logits.float().log_softmax(-1).transpose(0, 1).contiguous()
        loss = criterion(lp, target.to(args.device), inp, lengths) / lengths.sum().clamp_min(1)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step()
        scheduler.step()
        if step % 100 == 0 or step == args.steps:
            model.eval()
            real = validate(model, valid, args.device)
            synthetic = validate(model, stress, args.device)
            row = dict(step=step, loss=round(loss.item(), 4), real=real, synthetic=synthetic,
                       seconds=round(time.perf_counter() - start, 1))
            print(json.dumps(row), flush=True)
            history.append(row)
            score = (real['numeric'], synthetic['numeric'])
            if score > best:
                best = score
                torch.save(model.state_dict(), args.output / 'best.pt')
                (args.output / 'best.json').write_text(json.dumps(row, indent=2))
    (args.output / 'history.json').write_text(json.dumps(history, indent=2))
    model.load_state_dict(torch.load(args.output / 'best.pt', map_location='cpu', weights_only=True))
    export(model, args.output, valid[0][:32])


if __name__ == '__main__':
    main()
