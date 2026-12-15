"""Generated line pixels and network contracts, independent of private invoice data."""
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

np = pytest.importorskip('numpy')
pytest.importorskip('cv2')


@pytest.fixture
def samples(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from training import amount_samples
    return amount_samples


@pytest.fixture
def training(monkeypatch):
    pytest.importorskip('torch')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from training import train_amount
    return train_amount


def test_contrast_inversion_and_padding():
    from cninvoice._amount_pixels import prepare
    gray = np.full((16, 50), 255, np.uint8)
    gray[4:12, 25:30] = 0
    ink = prepare(gray)
    assert ink.shape == (32, 224) and ink.dtype == np.float32
    assert not ink[:, 100:].any() and ink.max() == 1
    np.testing.assert_allclose(ink, prepare(255 - gray), atol=.005)


def test_train_and_sdk_agree_on_decoding(training):
    from cninvoice._amount_ocr import _decode
    torch = training.torch
    model = training.AmountNet().eval()
    with torch.no_grad():
        logits = model(torch.randn(2, 1, 32, 224)).numpy()
    assert logits.shape == (2, 56, 15)
    assert training.greedy(logits) == [v[0] for v in _decode(logits)]


def test_manifest_prevents_training_and_validating_same_invoice(training, tmp_path):
    with Image.new('L', (60, 15), 200) as im:
        im.save(tmp_path / 'net.png')
    row = dict(row=0, file='net.png', value='12.50')
    data = tmp_path / 'manifest.json'
    data.write_text(json.dumps([dict(row, split='train'), dict(row, split='val')]))
    with pytest.raises(ValueError, match='Same invoice'):
        training.load_data(data)


def test_explicit_negative_sign_preserved(training, tmp_path):
    for idx in (0, 1):
        with Image.new('L', (60, 15), idx) as im:
            im.save(tmp_path / f'{idx}.png')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps([dict(row=i, split=s, file=f'{i}.png',
                                        value='-1.25', visible='¥-1.25')
                                    for i, s in enumerate(('train', 'val'))]))
    assert training.load_data(manifest)['train'][0][1] == '¥-1.25'


def test_stamp_is_repeatable_translucent_and_leaves_input_intact(samples):
    image = np.full((24, 110), 230, dtype=np.uint8)
    image[3:20, 10:15] = 0
    original = image.copy()
    marked = samples.stamp_noise(image, random.Random(14))
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(marked, samples.stamp_noise(image, random.Random(14)))
    assert marked.shape == image.shape and marked.dtype == image.dtype
    assert (marked <= image).all() and (marked < image).any()
    assert (marked[image > 0] > 0).all()


def test_synthetic_sign_probability_and_default(samples, monkeypatch):
    font = samples.ImageFont.load_default(size=40)
    monkeypatch.setattr(samples.ImageFont, 'truetype', lambda path, size: font)
    generator = samples.AmountSamples([__file__])

    def labels(**kwargs):
        rng = random.Random(27)
        return [generator.draw(rng, **kwargs)[1] for _ in range(64)]

    default = labels()
    assert default == labels(negative_probability=.17)
    assert any('-' in text for text in default)
    assert all('-' not in text for text in labels(negative_probability=0))
    negative = labels(negative_probability=1)
    assert any(negative) and all(not text or text.lstrip('¥').startswith('-') for text in negative)


def test_stamp_only_after_warmup_and_never_on_validation(training, samples, monkeypatch):
    stamps = []

    def mark(image, rng):
        stamps.append(image.shape)
        return image

    monkeypatch.setattr(samples, 'stamp_noise', mark)
    gray = np.full((24, 110), 240, np.uint8)
    data = [(gray, '¥12.34')]
    args = SimpleNamespace(seed=20, batch=1, steps=351, real_fraction=1, paper=False,
                           tiny=False, negative_probability=1, stamp_probability=1)
    stream = training.Stream(data, None, args)
    stream[349]
    assert not stamps
    _, labels, length = stream[350]
    assert ''.join(training.ALPHABET[i - 1] for i in labels[:length]) == '¥12.34'
    args.stamp_probability = 0
    stream[350]
    samples.degrade(gray, random.Random(23))
    assert training.make_batch(data)[1] == ['¥12.34']
    assert stamps == [gray.shape]


@pytest.mark.parametrize('flag,value', [('--stamp-probability', '1.1'),
                                        ('--negative-probability', '-0.01')])
def test_invalid_augmentation_probability_is_rejected(training, flag, value, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(sys, 'argv', ['train_amount', '--manifest', 'manifest.json', '--font',
                                     'font.ttf', '--output', str(tmp_path / 'model'), flag, value])
    with pytest.raises(SystemExit) as exc:
        training.main()
    assert exc.value.code == 2
    assert flag[2:] + ' must be between 0 and 1' in capsys.readouterr().err
