import os, csv, glob, time, json
from pathlib import Path
from utils_ocr import analyze_image   # import from your file

IMAGE_GLOBS = ["images/clear/*.jpg", "images/clear/*.png",
                "images/hard/*.jpg", "images/hard/*.png"]
OUT_TXT_DIR = Path("outputs/text")
OUT_META_DIR = Path("outputs/meta")
SUMMARY_CSV = OUT_META_DIR / "summary.csv"
OUT_TXT_DIR.mkdir(parents=True, exist_ok=True)
OUT_META_DIR.mkdir(parents=True, exist_ok=True)



def run_batch():
    rows = []
    t0 = time.perf_counter()
    imgs = [Path(p) for g in IMAGE_GLOBS for p in glob.glob(g)]
    if not imgs:
        print("No images found.")
        return
    print(f"Found {len(imgs)} images.\n")

    for i, path in enumerate(imgs, 1):
        print(f"[{i}/{len(imgs)}] {path.name}")
        try:
            out = analyze_image(str(path))
            stem = path.stem
            block_txt = OUT_TXT_DIR / f"{stem}_block.txt"
            full_txt  = OUT_TXT_DIR / f"{stem}_full.txt"
            json_path = OUT_META_DIR / f"{stem}.json"

            with open(block_txt, "w", encoding="utf-8") as f:
                f.write(out["ingredients_block_guess"])
            with open(full_txt, "w", encoding="utf-8") as f:
                f.write(out["ocr"]["full_text"])
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=2)

            rows.append({
                "file": path.name,
                "psm": out["ocr"]["psm"],
                "polarity": out["ocr"]["polarity"],
                "mean_conf": out["ocr"]["mean_conf"],
                "words": out["ocr"]["words"],
                "block_len": len(out["ingredients_block_guess"]),
                "full_len": len(out["ocr"]["full_text"]),
                "json_path": str(json_path),
                "error": ""
            })
        except Exception as e:
            print("  ERROR:", e)
            rows.append({"file": path.name, "error": str(e)})

    write_header = not SUMMARY_CSV.exists()
    with open(SUMMARY_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        if write_header: writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone. Processed {len(rows)} images in {time.perf_counter()-t0:.1f}s")

if __name__ == "__main__":
    run_batch()
