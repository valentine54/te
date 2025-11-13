import os
from pathlib import Path
import pandas as pd
from Levenshtein import distance as levenshtein_distance

from tessaract import analyze_image  # <-- import your function

# ---- PATHS ----
BASE_DIR = Path(__file__).resolve().parent           # .../PythonProject1/eval
IMAGE_DIR = BASE_DIR / "images" / "clear"            # eval/images/clear
CSV_PATH  = BASE_DIR
# 1. Load ground truth
df = pd.read_csv("ingredients_eval.csv")

results = []

for i, row in df.iterrows():
    filename = row["filename"]
    gt_text = str(row["ingredients_gt"]).strip()

    image_path = IMAGE_DIR / filename
    if not os.path.exists(image_path):
        print(f"[WARN] Image not found: {image_path}")
        continue

    # 2. Run your Tesseract pipeline
    out = analyze_image(image_path)
    pred = out["ingredients_block_guess"].strip()

    # 3. Compute Character Error Rate (CER)
    if len(gt_text) == 0:
        cer = 0.0 if len(pred) == 0 else 1.0
    else:
        cer = levenshtein_distance(gt_text, pred) / len(gt_text)

    results.append({
        "filename": filename,
        "ground_truth": gt_text,
        "prediction": pred,
        "cer": cer,
        "mean_conf": out["ocr"]["mean_conf"],
    })

# 4. Save results + summary
if not results:
    print("\nNo images were successfully processed. Check filenames and paths.")
else:
    res_df = pd.DataFrame(results)
    out_csv = BASE_DIR / "tess_ocr_eval_results.csv"
    res_df.to_csv(out_csv, index=False)

    print(res_df[["filename", "cer", "mean_conf"]])
    print("\nAverage CER:", res_df["cer"].mean())
    print(f"\nSaved detailed results to: {out_csv}")