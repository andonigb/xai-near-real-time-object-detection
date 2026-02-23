import argparse
import os
from pathlib import Path

import cv2
import numpy as np


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render DRISE saliency .npy files as heatmaps over an image."
    )
    parser.add_argument("--image", required=True, help="Path to the original image.")
    parser.add_argument("--saliency_dir", required=True, help="Folder with .npy saliency maps.")
    parser.add_argument("--out_dir", required=True, help="Output folder for .jpg heatmaps.")
    parser.add_argument("--alpha", type=float, default=0.45, help="Overlay strength (0-1).")
    return parser.parse_args()


def _load_image(image_path: Path) -> np.ndarray:
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    return img


def _prepare_saliency(saliency: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    # Squeeze extra dims (e.g., HxWx1, 1xHxW)
    saliency = np.squeeze(saliency)

    if saliency.ndim != 2:
        raise ValueError(f"Saliency must be 2D after squeeze, got shape {saliency.shape}")

    h, w = target_size
    if (saliency.shape[0], saliency.shape[1]) != (h, w):
        saliency = cv2.resize(saliency, (w, h), interpolation=cv2.INTER_LINEAR)

    # Normalize to [0, 255]
    saliency = saliency.astype(np.float32)
    min_val, max_val = float(np.min(saliency)), float(np.max(saliency))
    if max_val - min_val > 1e-8:
        saliency = (saliency - min_val) / (max_val - min_val)
    else:
        saliency = np.zeros_like(saliency, dtype=np.float32)
    saliency = (saliency * 255.0).clip(0, 255).astype(np.uint8)
    return saliency


def _overlay_heatmap(image: np.ndarray, saliency_u8: np.ndarray, alpha: float) -> np.ndarray:
    heatmap = cv2.applyColorMap(saliency_u8, cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 1.0 - alpha, heatmap, alpha, 0)


def main() -> None:
    args = _parse_args()
    image_path = Path(args.image)
    saliency_dir = Path(args.saliency_dir)
    out_dir = Path(args.out_dir)

    if not saliency_dir.is_dir():
        raise NotADirectoryError(f"saliency_dir is not a directory: {saliency_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    image = _load_image(image_path)
    target_size = (image.shape[0], image.shape[1])  # (h, w)

    npy_files = sorted(saliency_dir.glob("*.npy"))
    if not npy_files:
        raise FileNotFoundError(f"No .npy files found in {saliency_dir}")

    alpha = float(args.alpha)
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("--alpha must be between 0 and 1")

    for npy_path in npy_files:
        saliency = np.load(npy_path)
        saliency_u8 = _prepare_saliency(saliency, target_size)
        overlay = _overlay_heatmap(image, saliency_u8, alpha)

        out_name = npy_path.stem + ".jpg"
        out_path = out_dir / out_name
        cv2.imwrite(str(out_path), overlay)


if __name__ == "__main__":
    main()
