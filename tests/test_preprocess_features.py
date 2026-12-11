from __future__ import annotations

import numpy as np
import pytest

from visionai.features import FEATURE_SIZE, batch_features, image_features
from visionai.preprocess import IMAGENET_MEAN, IMAGENET_STD, Preprocessing, center_crop_square


def test_center_crop_keeps_the_middle():
    image = np.zeros((40, 100, 3), np.uint8)
    image[:, 30:70] = 255
    square = center_crop_square(image)
    assert square.shape == (40, 40, 3)
    assert square.min() == 255


@pytest.mark.parametrize(("side", "size"), [(64, 64), (200, 64), (32, 64)])
def test_prepare_resizes_to_input_size(side, size):
    image = np.random.default_rng(0).integers(0, 255, (side, side + 10, 3), dtype=np.uint8)
    prepared = Preprocessing(input_size=size).prepare(image)
    assert prepared.shape == (size, size, 3)
    assert prepared.dtype == np.uint8
    assert prepared.flags["C_CONTIGUOUS"]


def test_prepare_rejects_non_rgb_arrays():
    with pytest.raises(ValueError, match="uint8 RGB"):
        Preprocessing().prepare(np.zeros((64, 64), np.uint8))
    with pytest.raises(ValueError, match="uint8 RGB"):
        Preprocessing().prepare(np.zeros((64, 64, 3), np.float32))


def test_normalize_standardises_channels_first():
    pre = Preprocessing(input_size=16)
    image = np.full((16, 16, 3), 255, np.uint8)
    batch = pre.normalize([image, image])
    assert batch.shape == (2, 3, 16, 16)
    assert batch.dtype == np.float32
    expected = (1 - np.asarray(IMAGENET_MEAN)) / np.asarray(IMAGENET_STD)
    np.testing.assert_allclose(batch[0, :, 0, 0], expected, rtol=1e-6)
    assert pre.normalize(image).shape == (1, 3, 16, 16)


def test_preprocessing_round_trips_and_validates():
    pre = Preprocessing(input_size=96, mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25))
    assert Preprocessing.from_dict(pre.to_dict()) == pre
    with pytest.raises(ValueError, match="input_size"):
        Preprocessing(input_size=8)
    with pytest.raises(ValueError, match="std"):
        Preprocessing(std=(0.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="three values"):
        Preprocessing.from_dict({"input_size": 64, "mean": [0.5], "std": [1, 1, 1]})


def test_features_have_fixed_size_and_normalised_histograms():
    rng = np.random.default_rng(1)
    image = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    vector = image_features(image)
    assert vector.shape == (FEATURE_SIZE,)
    assert vector.dtype == np.float32
    assert vector[:128].sum() == pytest.approx(1.0, abs=1e-5)
    assert vector[128:144].sum() == pytest.approx(1.0, abs=1e-5)
    assert batch_features([image, image]).shape == (2, FEATURE_SIZE)
    assert batch_features([]).shape == (0, FEATURE_SIZE)


def test_features_separate_smooth_from_edgy_images():
    flat = np.full((64, 64, 3), 120, np.uint8)
    edgy = flat.copy()
    edgy[::4] = 250
    flat_vector, edgy_vector = image_features(flat), image_features(edgy)
    # All gradient mass of the flat image sits in the first (near-zero) bin.
    assert flat_vector[128] == pytest.approx(1.0)
    assert edgy_vector[128] < 0.9
