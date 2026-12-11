# src/degrade.py
# Synthetic lighting/camera degradation functions applied ONLY to copies of val/test crops
# to test robustness under glare, blur, and low-light conditions.

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter


def add_glare(img: Image.Image, intensity: float = 0.45, radius_frac: float = 0.28) -> Image.Image:
    """Add a soft bright glare spot on a copy of the image without mutating the original."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = rgb.shape

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.62, h * 0.35
    sigma = max(4.0, min(h, w) * radius_frac)
    mask = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma ** 2))[..., None]

    glared = np.clip(rgb + 255.0 * intensity * mask, 0, 255).astype(np.uint8)
    return Image.fromarray(glared, mode="RGB")


def add_blur(img: Image.Image, radius: float = 2.0) -> Image.Image:
    """Apply Gaussian blur to simulate out-of-focus camera capture."""
    return img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=radius))


def add_darkness(img: Image.Image, factor: float = 0.45) -> Image.Image:
    """Darken image brightness to simulate under-illuminated inspection."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) * float(factor)
    darkened = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(darkened, mode="RGB")


def degrade_split_copies(
    split_csv: Path,
    out_root: Path,
    mode: str,
) -> Path:
    """
    Create degraded copies ('glare', 'blur', or 'darkness') for a split CSV (val or test)
    inside `out_root / mode` and write a corresponding CSV. Original crops stay untouched.
    """
    mode_fn = {
        "glare": add_glare,
        "blur": add_blur,
        "darkness": add_darkness,
    }
    if mode not in mode_fn:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from {list(mode_fn.keys())}.")

    fn = mode_fn[mode]
    df = pd.read_csv(split_csv)
    out_img_dir = out_root / mode / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    new_rows = []
    for idx, row in enumerate(df.itertuples(index=False)):
        src_path = Path(row.path)
        with Image.open(src_path) as im:
            deg_im = fn(im)
        dst_path = out_img_dir / f"{mode}_{idx:06d}_{src_path.name}"
        deg_im.save(dst_path, quality=95)
        new_rows.append({
            "path": str(dst_path),
            "label": row.label,
            "board_id": row.board_id,
            "split": row.split,
            "degradation": mode,
        })

    out_df = pd.DataFrame(new_rows)
    out_csv = out_root / mode / f"{Path(split_csv).stem}_{mode}.csv"
    out_df.to_csv(out_csv, index=False)
    return out_csv
