# Label-free descriptor routines from research commit 54d8ec1e54572a5dc87776b1b43ba9767d6474ed.
from pathlib import Path

import cv2
import numpy as np


def append_summary(values: np.ndarray, prefix: str, quantiles: list[float], names: list[str], output: list[float]) -> None:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        stats = [0.0, 0.0, *([0.0] * len(quantiles))]
    else:
        stats = [float(values.mean()), float(values.std()), *[float(x) for x in np.quantile(values, quantiles)]]
    suffixes = ["mean", "std", *[f"q{int(q * 100):02d}" for q in quantiles]]
    names.extend(f"{prefix}_{suffix}" for suffix in suffixes)
    output.extend(stats)


def extract_one(image_path: Path, config: dict) -> tuple[list[str], np.ndarray]:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Cannot read {image_path}")
    width = int(config["resize"]["width"])
    height = int(config["resize"]["height"])
    bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    rgb_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mask = rgb_u8.max(axis=2) > int(config["mask"]["minimum_max_rgb"])
    if int(mask.sum()) < 64:
        raise RuntimeError(f"Degenerate foreground mask: {image_path}")

    rgb = rgb_u8.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] /= 179.0
    hsv[..., 1:] /= 255.0
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] /= 255.0
    lab[..., 1:] = (lab[..., 1:] - 128.0) / 127.0
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    quantiles = [float(q) for q in config["summary_quantiles"]]
    names: list[str] = []
    output: list[float] = []

    channels = {
        "r": rgb[..., 0], "g": rgb[..., 1], "b": rgb[..., 2],
        "h": hsv[..., 0], "s": hsv[..., 1], "v": hsv[..., 2],
        "lab_l": lab[..., 0], "lab_a": lab[..., 1], "lab_b": lab[..., 2],
        "gray": gray,
    }
    for name, channel in channels.items():
        append_summary(channel[mask], name, quantiles, names, output)

    rgb_sum = rgb.sum(axis=2) + 1e-6
    for index, name in enumerate(("chrom_r", "chrom_g", "chrom_b")):
        append_summary((rgb[..., index] / rgb_sum)[mask], name, quantiles, names, output)

    bins = int(config["histogram_bins"])
    for name in ("r", "g", "b", "h", "s", "v", "gray"):
        histogram, _ = np.histogram(channels[name][mask], bins=bins, range=(0.0, 1.0), density=False)
        histogram = histogram.astype(np.float64) / max(1, histogram.sum())
        names.extend(f"{name}_hist_{i:02d}" for i in range(bins))
        output.extend(float(x) for x in histogram)

    grid = int(config["spatial_grid"])
    for row in range(grid):
        y0, y1 = row * height // grid, (row + 1) * height // grid
        for column in range(grid):
            x0, x1 = column * width // grid, (column + 1) * width // grid
            local_mask = mask[y0:y1, x0:x1]
            names.append(f"grid_{row}_{column}_mask_fraction")
            output.append(float(local_mask.mean()))
            for name in ("r", "g", "b", "h", "s", "v", "lab_l", "lab_a", "lab_b"):
                local = channels[name][y0:y1, x0:x1][local_mask]
                names.append(f"grid_{row}_{column}_{name}_mean")
                output.append(float(local.mean()) if local.size else 0.0)

    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    binary = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    geometry = {
        "mask_fraction": float(mask.mean()),
        "bbox_width_fraction": float((x1 - x0 + 1) / width),
        "bbox_height_fraction": float((y1 - y0 + 1) / height),
        "bbox_aspect": float((x1 - x0 + 1) / max(1, y1 - y0 + 1)),
        "centroid_x": float(xs.mean() / width),
        "centroid_y": float(ys.mean() / height),
        "contour_perimeter_normalized": float(perimeter / (2.0 * (width + height))),
        "contour_circularity": float(4.0 * np.pi * area / max(1e-6, perimeter * perimeter)),
        "contour_solidity": float(area / max(1e-6, hull_area)),
    }
    names.extend(geometry)
    output.extend(geometry.values())

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.sqrt(gx * gx + gy * gy)
    append_summary(gradient[mask], "gradient", quantiles, names, output)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    append_summary(np.abs(laplacian[mask]), "laplacian_abs", quantiles, names, output)

    center = gray[1:-1, 1:-1]
    center_mask = mask[1:-1, 1:-1]
    neighbors = [
        gray[:-2, :-2], gray[:-2, 1:-1], gray[:-2, 2:], gray[1:-1, 2:],
        gray[2:, 2:], gray[2:, 1:-1], gray[2:, :-2], gray[1:-1, :-2],
    ]
    lbp = np.zeros_like(center, dtype=np.uint8)
    for bit, neighbor in enumerate(neighbors):
        lbp |= ((neighbor >= center).astype(np.uint8) << bit)
    lbp_bins = int(config["lbp_bins"])
    histogram, _ = np.histogram(lbp[center_mask], bins=lbp_bins, range=(0, 256), density=False)
    histogram = histogram.astype(np.float64) / max(1, histogram.sum())
    names.extend(f"lbp_hist_{i:02d}" for i in range(lbp_bins))
    output.extend(float(x) for x in histogram)

    values = np.asarray(output, dtype=np.float32)
    if not np.isfinite(values).all():
        raise RuntimeError(f"Non-finite radiomics in {image_path}")
    return names, values
