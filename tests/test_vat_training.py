"""Training-only geometry and decoding, with no real invoice images or weights."""
from pathlib import Path
import random
import sys

import pytest

np = pytest.importorskip('numpy')


@pytest.fixture
def geometry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'training'))
    import vat_augmentation
    return vat_augmentation


def test_sideways_invoice_boxes_are_projected_from_four_corners(geometry):
    boxes = np.array([[90, 60, 130, 75]], dtype=np.float32)
    rotate = np.array([[0, -1, 320], [1, 0, 0], [0, 0, 1]])
    np.testing.assert_array_equal(geometry.project_boxes(boxes, rotate, 320), [[245, 90, 260, 130]])
    shear = np.array([[1, -1, 0], [0, 1, 0], [0, 0, 1]])
    np.testing.assert_array_equal(geometry.project_boxes(boxes, shear, 320), [[15, 60, 70, 75]])
    np.testing.assert_array_equal(boxes, [[90, 60, 130, 75]])


def test_photo_transform_keeps_visible_text_in_box(geometry):
    pixels = np.full((320, 320, 3), 255, np.uint8)
    pixels[165:179, 190:235] = 0
    boxes = np.array([[190, 165, 235, 179]], dtype=np.float32)
    for seed in range(15):
        img, bbox = geometry.augment_vat(pixels, boxes, random.Random(seed))
        ys, xs = np.where(img[:, :, 0] < 72)
        assert xs.size > 0
        x1, y1, x2, y2 = bbox[0]
        assert x1 - 2 <= xs.min() <= xs.max() <= x2 + 2
        assert y1 - 2 <= ys.min() <= ys.max() <= y2 + 2
    assert pixels[166, 193, 0] == 0 and pixels[0, 0, 0] == 255


@pytest.fixture
def centers(monkeypatch):
    pytest.importorskip('torch')
    pytest.importorskip('torchvision')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'training'))
    import train_vat_centers
    return train_vat_centers


def test_decoder_separates_classes_and_returns_sdk_coordinates(centers):
    torch = centers.torch
    heat = torch.full((1, 4, 80, 80), -10.)
    heat[0, 2, 12, 18] = 10
    geom = torch.zeros(1, 16, 80, 80)
    geom[0, 8:12, 12, 18] = torch.tensor([.25, -.25, np.log(2), 0.])
    boxes, scores = centers.decode((heat, geom))
    torch.testing.assert_close(boxes[0, 2], torch.tensor([59., 41., 91., 57.]))
    assert (scores[0] >= .35).tolist() == [False, False, True, False]


def test_missing_tax_is_not_a_training_target(centers):
    torch = centers.torch
    truth = torch.zeros(1, 4, 4)
    truth[0, 2] = torch.tensor([45., 53., 81., 64.])
    heat = torch.zeros(1, 4, 80, 80, requires_grad=True)
    shape = torch.zeros(1, 16, 80, 80, requires_grad=True)
    loss = centers.loss_fn((heat, shape), truth)
    assert torch.isfinite(loss)
    loss.backward()
    assert (heat.grad[0, 1] >= 0).all() and (heat.grad[0, 2] < 0).sum() == 1
    assert shape.grad[0, 4:8].abs().sum() == 0
    assert shape.grad[0, 8:12].abs().sum() > 0


def test_center_training_rejects_duplicate_field_class(centers):
    torch = centers.torch
    sample = torch.zeros((3, 320, 320)), {'labels': torch.tensor([2, 2]), 'boxes': torch.zeros((2, 4))}
    with pytest.raises(ValueError, match='Duplicate'):
        centers.pack([sample])
