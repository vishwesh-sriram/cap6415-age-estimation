"""Detect the face in every image and save an enlarged, square face crop.

Why: the pretrained models shrink each 640x640 image to 224-518 pixels, which blurs
fine age cues (skin texture, wrinkles, grey hair). A crop around the face keeps more
detail where it matters.

Detector: OpenCV YuNet (MIT licence), file checkpoints/third_party/face_detection_yunet_2023mar.onnx
  download: https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx
  sha256:   8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4

Crop rule: take the most confident face, make a square box MARGIN x the larger face side
(a tight face crop: forehead to chin), centred on the face, shifted to stay inside the image.
If no face is found, fall back to the full image (logged).

Output: data/cache/faces/<image name> (git-ignored) and results/face_detection.csv
Usage (from the project root):  python scripts/make_face_crops.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ROOT, TEST_CSV, TEST_IMG_DIR, TRAIN_IMG_DIR, load_train, read_csv  # noqa: E402

DETECTOR = ROOT / "checkpoints" / "third_party" / "face_detection_yunet_2023mar.onnx"
OUT_DIR = ROOT / "data" / "cache" / "faces"
MARGIN = 1.15     # crop side = 1.15 x larger face-box side (tight: portraits are already close-ups; 1.8 gave the whole image for 269/472)
SCORE_MIN = 0.6   # minimum detector confidence
CROP_SIZE = 448   # saved crop resolution (pixels)


def square_box(x, y, w, h, W, H):
    side = int(min(max(w, h) * MARGIN, W, H))
    cx, cy = x + w / 2, y + h / 2
    x0 = int(np.clip(cx - side / 2, 0, W - side))
    y0 = int(np.clip(cy - side / 2, 0, H - side))
    return x0, y0, side


def main():
    if not DETECTOR.exists():
        sys.exit(f"Missing detector file {DETECTOR}. See the download link at the top of this script.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train = load_train()
    items = [(n, TRAIN_IMG_DIR / n) for n in train.Image]
    items += [(n, TEST_IMG_DIR / n) for n in read_csv(TEST_CSV).Image if (TEST_IMG_DIR / n).exists()]

    det = cv2.FaceDetectorYN.create(str(DETECTOR), "", (640, 640), SCORE_MIN, 0.3, 50)
    rows = []
    for name, path in items:
        img = cv2.imread(str(path))
        H, W = img.shape[:2]
        det.setInputSize((W, H))
        _, faces = det.detect(img)
        n_faces = 0 if faces is None else len(faces)
        if n_faces:
            f = faces[np.argmax(faces[:, -1])]
            x, y, w, h, score = *f[:4], f[-1]
            x0, y0, side = square_box(x, y, w, h, W, H)
            crop = img[y0:y0 + side, x0:x0 + side]
        else:
            x = y = w = h = score = np.nan
            x0, y0, side = 0, 0, min(W, H)
            crop = img
        cv2.imwrite(str(OUT_DIR / name), cv2.resize(crop, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_CUBIC),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append(dict(Image=name, n_faces=n_faces, score=score, face_w=w, face_h=h, crop_x=x0, crop_y=y0, crop_side=side))

    log = pd.DataFrame(rows)
    log.to_csv(ROOT / "results" / "face_detection.csv", index=False, float_format="%.3f")
    found = log.n_faces > 0
    print(f"images: {len(log)}  face found: {found.sum()}  fallback (no face): {(~found).sum()}  "
          f"multiple faces: {(log.n_faces > 1).sum()}")
    print(f"face width px: median {log.face_w.median():.0f}, min {log.face_w.min():.0f}, max {log.face_w.max():.0f}; "
          f"crop side px: median {log.crop_side.median():.0f}")
    if (~found).any():
        print("no-face images:", log.Image[~found].tolist()[:10])


if __name__ == "__main__":
    main()
