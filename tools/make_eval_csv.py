from pathlib import Path
import csv

# Folder with your 30 (or more) eval images
IMG_DIR = Path("eval/images/clear")
OUT_CSV = Path("eval/ingredients_eval.csv")

# Number of images you want to evaluate
N_IMAGES = 30

# Extensions we treat as images
EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def main():
    if not IMG_DIR.exists():
        print(f"Image folder not found: {IMG_DIR}")
        return

    # Collect and sort image filenames
    imgs = sorted(
        f.name for f in IMG_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in EXTS
    )

    if not imgs:
        print("No images found in eval/images/clear")
        return

    # Take the first N_IMAGES
    imgs = imgs[:N_IMAGES]
    print(f"Preparing CSV for {len(imgs)} images.")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # Header
        writer.writerow(["filename", "ingredients_gt"])
        # One row per image with empty GT
        for name in imgs:
            writer.writerow([name, ""])

    print(f"CSV written to: {OUT_CSV.resolve()}")

if __name__ == "__main__":
    main()
