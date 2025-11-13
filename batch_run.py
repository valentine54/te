import os, csv, glob, time
from pathlib import Path
from eval.tessaract import analyze_image

# ---- Config ----
IMAGE_GLOBS = ["images/*.jpg", "images/*.jpeg", "images/*.png", "images/*.webp"]
OUT_TXT_DIR = Path("outputs/text")
OUT_META_DIR = Path("outputs/meta")
SUMMARY_CSV = OUT_META_DIR / "summary.csv"

# Ensure output dirs exist
OUT_TXT_DIR.mkdir(parents=True, exist_ok=True)
OUT_META_DIR.mkdir(parents=True, exist_ok=True)

def iter_image_paths():
    seen = set()
    for pattern in IMAGE_GLOBS:
        for p in glob.glob(pattern):
            p = os.path.abspath(p)
            if p not in seen:
                seen.add(p)
                yield Path(p)

def run_batch():
    rows = []
    t0 = time.perf_counter()

    paths = list(iter_image_paths())
    if not paths:
        print("No images found. Put files in the 'images/' folder.")
        return

    print(f"Found {len(paths)} images. Starting OCR…\n")
    for i, img_path in enumerate(paths, 1):
        stem = img_path.stem
        print(f"[{i}/{len(paths)}] {img_path.name}")

        try:
            out = analyze_image(str(img_path))  # <-- your existing function

            # Write per-image text files
            block_txt = OUT_TXT_DIR / f"{stem}_block.txt"
            full_txt  = OUT_TXT_DIR / f"{stem}_full.txt"
            with open(block_txt, "w", encoding="utf-8") as f:
                f.write(out["ingredients_block_guess"])
            with open(full_txt, "w", encoding="utf-8") as f:
                f.write(out["ocr"]["full_text"])

            # Collect a row for the CSV
            rows.append({
                "file": img_path.name,
                "psm": out["ocr"]["psm"],
                "polarity": out["ocr"]["polarity"],
                "mean_conf": out["ocr"]["mean_conf"],
                "words": out["ocr"]["words"],
                "block_len": len(out["ingredients_block_guess"]),
                "full_len": len(out["ocr"]["full_text"]),
                "block_path": str(block_txt),
                "full_path": str(full_txt),
                "error": "",
            })

        except Exception as e:
            print(f"  ERROR: {e}")
            rows.append({
                "file": img_path.name,
                "psm": "", "polarity": "", "mean_conf": "", "words": "",
                "block_len": "", "full_len": "",
                "block_path": "", "full_path": "",
                "error": str(e),
            })

    # Write / append CSV summary
    write_header = not SUMMARY_CSV.exists()
    with open(SUMMARY_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file","psm","polarity","mean_conf","words",
                "block_len","full_len","block_path","full_path","error"
            ]
        )
        if write_header:
            writer.writeheader()
        writer.writerows(rows)

    dt = time.perf_counter() - t0
    print(f"\nDone. Wrote {len(rows)} rows to {SUMMARY_CSV} in {dt:.1f}s.")

if __name__ == "__main__":
    run_batch()
