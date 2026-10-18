import cv2
import numpy as np

from saneclip.data.faces import align_crop, laplacian_var, sample_frame_indices


def test_frame_indices():
    idx = sample_frame_indices(100, 32)
    assert len(idx) == 32 and idx[0] == 0 and idx[-1] == 99 and (np.diff(idx) > 0).all()
    assert list(sample_frame_indices(5, 32)) == [0, 1, 2, 3, 4]  # short video: every frame once
    assert len(sample_frame_indices(0, 32)) == 0


def _scene(angle=0.0):
    """Gray frame with a bright square 'face' (200x200) centred at (300, 250), optionally rotated."""
    img = np.full((500, 600, 3), 60, np.uint8)
    pts = cv2.boxPoints(((300, 250), (200, 200), angle)).astype(np.int32)
    cv2.fillConvexPoly(img, pts, (220, 220, 220))
    return img


def test_unrotated_crop_is_centred_and_has_margin():
    img = _scene(0)
    # bbox is the face; eyes on a horizontal line -> angle 0
    crop = align_crop(img, (200, 150, 400, 350), [(260, 220), (340, 220), (300, 260), (270, 310), (330, 310)])
    assert crop.shape == (224, 224, 3)
    assert crop[112, 112].mean() > 200                      # face centre bright
    assert crop[5, 5].mean() < 80                           # corner is background (1.3x margin leaves a border)
    face_frac = (crop.mean(2) > 150).mean()
    assert abs(face_frac - (200 / 260) ** 2) < 0.04         # face covers 1/1.3 of the width


def test_rotated_face_is_levelled():
    img = _scene(30)  # face rotated by 30 degrees
    a = np.radians(30)
    le = (300 - 40 * np.cos(a), 250 - 40 * np.sin(a)); re = (300 + 40 * np.cos(a), 250 + 40 * np.sin(a))
    crop = align_crop(img, (200, 150, 400, 350), [le, re, (300, 270), (280, 310), (320, 310)])
    ys, xs = np.nonzero(crop.mean(2) > 150)
    # after roll alignment the bright square is axis aligned: its bounding box is almost fully filled
    area = (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
    assert len(xs) / area > 0.95


def test_extreme_roll_is_not_rotated_when_clamped():
    img = _scene(0)
    a = np.radians(80)  # eye line at 80 degrees: unreliable landmarks (profile face)
    le = (300 - 40 * np.cos(a), 250 - 40 * np.sin(a)); re = (300 + 40 * np.cos(a), 250 + 40 * np.sin(a))
    kps = [le, re, (300, 270), (280, 310), (320, 310)]
    unrot = align_crop(img, (200, 150, 400, 350), kps, max_roll=45)
    ref = align_crop(img, (200, 150, 400, 350), [(260, 220), (340, 220), (300, 260), (270, 310), (330, 310)])
    assert np.array_equal(unrot, ref)                                   # clamped -> identical to the unrotated crop
    assert not np.array_equal(align_crop(img, (200, 150, 400, 350), kps), ref)  # unclamped would rotate
    from saneclip.data.faces import roll_angle
    assert abs(roll_angle(kps) - 80) < 1e-6


def test_to224_square_crop_and_matched_variant():
    from saneclip.data.faces import to224
    rng = np.random.default_rng(0)
    tall = rng.integers(0, 255, (218, 178, 3), dtype=np.uint8)          # CelebA-style 178x218 (w x h)
    assert to224(tall).shape == (224, 224, 3)
    big = rng.integers(0, 255, (1024, 1024, 3), dtype=np.uint8)
    small = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
    assert to224(small).shape == to224(big).shape == (224, 224, 3)
    exact = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
    assert np.array_equal(to224(exact), exact)                            # already 224: untouched
    # matched variant: images of very different native size end up with the same effective resolution (same blur level)
    noise_big = cv2.resize(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8), (1024, 1024), interpolation=cv2.INTER_NEAREST)
    noise_small = cv2.resize(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST)
    a, b = laplacian_var(to224(noise_big, "matched")), laplacian_var(to224(noise_small, "matched"))
    assert 0.5 < a / b < 2.0
    assert laplacian_var(to224(noise_big)) != laplacian_var(to224(noise_big, "matched"))


def test_laplacian_var_detects_blur():
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)
    blur = cv2.GaussianBlur(sharp, (15, 15), 5)
    assert laplacian_var(sharp) > 20 * laplacian_var(blur)
