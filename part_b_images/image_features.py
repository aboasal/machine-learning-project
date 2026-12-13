from pathlib import Path
from typing import Union

import cv2
import numpy as np

DEFAULT_IMG_SIZE = (128, 128)
DEFAULT_BINS = 32
JOINT_3D_DIM = 144
HOG_DIM = 324
FEATURE_DIM = DEFAULT_BINS * 6 + JOINT_3D_DIM + HOG_DIM


def _prepare_three_channel_image(
    image_input: Union[str, Path, np.ndarray],
    is_rgb: bool,
) -> tuple[np.ndarray, int, int]:
    if isinstance(image_input, (str, Path)):
        img = cv2.imread(str(image_input))
        if img is None:
            raise ValueError(f"Could not read image from path: {image_input}")
        return img, cv2.COLOR_BGR2HSV, cv2.COLOR_BGR2GRAY

    if not isinstance(image_input, np.ndarray):
        raise TypeError(
            "image_input must be a file path (str/Path) or a numpy.ndarray."
        )

    if image_input.size == 0:
        raise ValueError("Input image array is empty.")

    img = image_input
    if np.issubdtype(img.dtype, np.floating):
        max_val = float(np.max(img))
        if max_val <= 1.0:
            img = np.clip(img * 255.0, 0.0, 255.0).round().astype(np.uint8)
        else:
            img = np.clip(img, 0.0, 255.0).round().astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return img, cv2.COLOR_BGR2HSV, cv2.COLOR_BGR2GRAY

    if img.ndim == 3 and img.shape[2] == 1:
        img = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
        return img, cv2.COLOR_BGR2HSV, cv2.COLOR_BGR2GRAY

    if img.ndim == 3 and img.shape[2] == 4:
        drop_alpha_code = cv2.COLOR_RGBA2RGB if is_rgb else cv2.COLOR_BGRA2BGR
        img = cv2.cvtColor(img, drop_alpha_code)
    elif img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Unsupported image array shape: {img.shape}")

    hsv_code = cv2.COLOR_RGB2HSV if is_rgb else cv2.COLOR_BGR2HSV
    gray_code = cv2.COLOR_RGB2GRAY if is_rgb else cv2.COLOR_BGR2GRAY
    return img, hsv_code, gray_code


def _compute_hog_64(gray_64: np.ndarray) -> np.ndarray:
    gray_f = gray_64.astype(np.float32)
    dx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=1)
    dy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=1)
    mag, ang = cv2.cartToPolar(dx, dy, angleInDegrees=True)
    ang = np.mod(ang, 180.0)

    exact_bin = ang / 20.0
    b0 = np.floor(exact_bin).astype(np.int32) % 9
    w1 = exact_bin - np.floor(exact_bin)
    w0 = 1.0 - w1
    b1 = (b0 + 1) % 9

    cell_hists = np.zeros((4, 4, 9), dtype=np.float32)
    for r in range(4):
        r0, r1 = r * 16, (r + 1) * 16
        for c in range(4):
            c0, c1 = c * 16, (c + 1) * 16
            c_mag = mag[r0:r1, c0:c1].ravel()
            c_b0 = b0[r0:r1, c0:c1].ravel()
            c_b1 = b1[r0:r1, c0:c1].ravel()
            c_w0 = w0[r0:r1, c0:c1].ravel()
            c_w1 = w1[r0:r1, c0:c1].ravel()
            hist = np.bincount(c_b0, weights=c_mag * c_w0, minlength=9)
            hist += np.bincount(c_b1, weights=c_mag * c_w1, minlength=9)
            cell_hists[r, c] = hist.astype(np.float32)

    blocks = []
    for br in range(3):
        for bc in range(3):
            block = cell_hists[br : br + 2, bc : bc + 2].ravel()
            block = block / np.sqrt(float(np.sum(block * block)) + 1e-6)
            block = np.clip(block, 0.0, 0.2)
            block = block / np.sqrt(float(np.sum(block * block)) + 1e-6)
            blocks.append(block)

    hog_feat = np.concatenate(blocks).astype(np.float32)
    hog_feat = hog_feat / (hog_feat.sum() + 1e-7)
    return np.sqrt(hog_feat).astype(np.float32)


def _extract_1d_hsv_hist(hsv_img: np.ndarray, bins: int) -> np.ndarray:
    channel_ranges = [(0, 180), (0, 256), (0, 256)]
    channel_hists = []
    for channel_idx, ch_range in enumerate(channel_ranges):
        hist, _ = np.histogram(
            hsv_img[:, :, channel_idx],
            bins=bins,
            range=ch_range,
        )
        hist = hist.astype(np.float32)
        hist = hist / (hist.sum() + 1e-7)
        channel_hists.append(np.sqrt(hist).astype(np.float32))
    return np.concatenate(channel_hists).astype(np.float32)


def extract_flower_features(
    image_input: Union[str, Path, np.ndarray],
    img_size: tuple[int, int] = DEFAULT_IMG_SIZE,
    bins: int = DEFAULT_BINS,
    is_rgb: bool = False,
) -> np.ndarray:
    img, hsv_code, gray_code = _prepare_three_channel_image(image_input, is_rgb=is_rgb)

    resized = cv2.resize(img, img_size, interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(resized, hsv_code)
    hsv_global = _extract_1d_hsv_hist(hsv, bins)

    h_img, w_img = hsv.shape[:2]
    r0, r1 = h_img // 4, h_img - h_img // 4
    c0, c1 = w_img // 4, w_img - w_img // 4
    hsv_center = _extract_1d_hsv_hist(hsv[r0:r1, c0:c1], bins)

    hist_3d = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        None,
        [6, 6, 4],
        [0, 180, 0, 256, 0, 256],
    ).flatten().astype(np.float32)
    hist_3d = np.sqrt(hist_3d / (hist_3d.sum() + 1e-7)).astype(np.float32)

    gray = cv2.cvtColor(resized, gray_code)
    gray_64 = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    hog_feat = _compute_hog_64(gray_64)

    return np.concatenate([hsv_global, hsv_center, hist_3d, hog_feat]).astype(np.float32)
