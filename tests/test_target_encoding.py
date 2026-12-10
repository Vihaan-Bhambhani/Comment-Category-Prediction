import numpy as np

from src.target_encoding import (
    FEATURE_NAMES,
    PostTargetEncoder,
    cross_fit_target_encode,
)


def test_cross_fitted_target_encoding_has_expected_shape_and_finite_values():
    post_ids = np.array([1] * 20 + [2] * 20 + [3] * 20 + [4] * 20)
    y = np.array([0, 1, 2, 3] * 20)
    encoded = cross_fit_target_encode(post_ids, y, n_splits=4, random_state=42)
    assert encoded.shape == (80, len(FEATURE_NAMES))
    assert np.isfinite(encoded).all()


def test_unique_post_id_does_not_receive_its_own_label():
    # Each ID occurs once. OOF encodings must fall back to the fold's global
    # statistics, rather than encode the corresponding row's own class.
    post_ids = np.arange(40)
    y = np.array([0, 1, 2, 3] * 10)
    encoded = cross_fit_target_encode(post_ids, y, n_splits=4, random_state=7)
    # No post has a training-fold history, so log count is zero for every row.
    assert np.allclose(encoded[:, 0], 0.0)
    # Its class-rate features equal fold priors, not a one-hot vector of y[i].
    assert not np.allclose(encoded[:, 1:5], np.eye(4)[y])


def test_fitted_encoder_can_transform_unseen_posts():
    post_ids = [10, 10, 20, 20, 30, 30, 40, 40]
    y = [0, 0, 1, 1, 2, 2, 3, 3]
    encoder = PostTargetEncoder().fit(post_ids, y)
    transformed = encoder.transform([10, 999])
    assert transformed.shape == (2, len(FEATURE_NAMES))
    assert transformed[1, 0] == 0.0
    assert np.isfinite(transformed).all()
