import pandas as pd, json, difflib, re
from pathlib import Path

GT_PATH = Path("labels/gt.csv")         # columns: image_path,ingredients_text
OCR_DIR = Path("outputs/meta")

def normalize(t):
    t = t.lower()
    t = re.sub(r'[^a-z0-9,;()/%\- ]+', '', t)
    return re.sub(r'\s+', ' ', t).strip()

def cer(ref, hyp):
    sm = difflib.SequenceMatcher(None, ref, hyp)
    return 1 - sm.ratio()

def score():
    gt = pd.read_csv(GT_PATH)
    rows = []
    for _, r in gt.iterrows():
        name = Path(r["image_path"]).stem
        json_file = OCR_DIR / f"{name}.json"
        if not json_file.exists():
            continue
        hyp = json.load(open(json_file, encoding="utf-8"))["ingredients_block_guess"]
        ref_n, hyp_n = normalize(r["ingredients_text"]), normalize(hyp)
        rows.append({"image": name, "CER": cer(ref_n, hyp_n)})
    df = pd.DataFrame(rows)
    print(df.describe())
    df.to_csv("outputs/meta/score_summary.csv", index=False)

if __name__ == "__main__":
    score()
