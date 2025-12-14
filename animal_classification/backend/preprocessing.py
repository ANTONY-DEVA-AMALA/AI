from PIL import Image, UnidentifiedImageError
import numpy as np

def extract_color_histogram(image_path, bins=(8, 8, 8)):
    try:
        image = Image.open(image_path).convert("RGB").resize((100, 100))
    except (UnidentifiedImageError, OSError):
        print(f"[WARN] Skipping invalid or corrupted image: {image_path}")
        return None

    image_np = np.array(image)
    hist = np.histogramdd(
        image_np.reshape(-1, 3),
        bins=bins,
        range=[(0, 256)] * 3
    )[0]

    hist = hist.flatten()
    total = hist.sum()

    if total == 0:
        return None

    return hist / total
