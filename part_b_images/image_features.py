# Shared image feature extractor for Part B training and the GUI

import cv2
import numpy as np

# Works for any (width, height), easy to change live during the discussion
IMG_SIZE = (64, 64)


def extract_features(img_bgr):
    # Resize every image to one fixed size and normalize pixel values to [0, 1]
    resized = cv2.resize(img_bgr, IMG_SIZE, interpolation=cv2.INTER_AREA)
    img_norm = resized.astype(np.float32) / 255.0

    # For float32 [0, 1] images, OpenCV outputs H in [0, 360] and S, V in [0, 1]
    hsv = cv2.cvtColor(img_norm, cv2.COLOR_BGR2HSV)

    # 8x8x8 joint HSV histogram (512 features); upper bounds exceed 360 and 1.0 to include edge values
    hist = cv2.calcHist(
        [hsv], [0, 1, 2], None, [8, 8, 8], [0, 360.01, 0, 1.001, 0, 1.001]
    ).flatten()

    # Dividing by sum makes counts size-independent; sqrt reduces dominant background bins so petal colors stand out
    hist = np.sqrt(hist / (hist.sum() + 1e-7))
    return hist.astype(np.float32)
