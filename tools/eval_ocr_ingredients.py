import csv
from pathlib import Path
from difflib import SequenceMatcher

# import your existing analyze_image function
from eval.tessaract import analyze_image  # change this!

EVAL_DIR = Path("eval")
IMG_DIR = EVAL_DIR / "images"
GT_CSV  = EVAL_DIR / "ground_truth.csv"


def char_similarity(a: str, b: str) -> float:
    """Character-level similarity (0–1)."""
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def word_metrics(pred: str, gt: str):
    """Very simple word-level precision/recall/F1 (order ignored)."""
    # you can tweak the splitting; here we split on commas/semicolons/whitespace
    import re
    def to_set(s):
        toks = re.split(r"[,;()\s]+", s.lower())
        return {t for t in toks if t}

    P = to_set(pred)
    G = to_set(gt)

    if not P and not G:
        return 1.0, 1.0, 1.0

    if not P or not G:
        return 0.0, 0.0, 0.0

    tp = len(P & G)
    prec = tp / len(P) if P else 0.0
    rec  = tp / len(G) if G else 0.0
    if prec + rec == 0:
        f1 = 0.0
    else:
        f1 = 2 * prec * rec / (prec + rec)
    return prec, rec, f1


def main():
    rows = []
    with open(GT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    results = []
    for row in rows:
        fname = row["filename"]
        gt = row["ingredients_gt"]
        img_path = IMG_DIR / fname
        if not img_path.exists():
            print(f"[WARN] Missing image for {fname}")
            continue

        print(f"Processing {fname}...")
        try:
            out = analyze_image(str(img_path))
            pred = out["ingredients_block_guess"]
        except Exception as e:
            print(f"  ERROR on {fname}: {e}")
            pred = ""

        c_sim = char_similarity(pred, gt)
        prec, rec, f1 = word_metrics(pred, gt)

        results.append({
            "filename": fname,
            "char_sim": c_sim,
            "word_prec": prec,
            "word_rec": rec,
            "word_f1": f1,
            "pred": pred,
            "gt": gt,
        })

    if not results:
        print("No results to report.")
        return

    # aggregate metrics
    import statistics as stats
    mean_char = stats.mean(r["char_sim"] for r in results)
    mean_prec = stats.mean(r["word_prec"] for r in results)
    mean_rec  = stats.mean(r["word_rec"]  for r in results)
    mean_f1   = stats.mean(r["word_f1"]   for r in results)

    print("\n=== SUMMARY ===")
    print(f"Images evaluated: {len(results)}")
    print(f"Avg char similarity: {mean_char:.3f}")
    print(f"Avg word precision: {mean_prec:.3f}")
    print(f"Avg word recall:    {mean_rec:.3f}")
    print(f"Avg word F1:        {mean_f1:.3f}")

    # show worst few so you can inspect
    print("\n=== WORST 5 BY CHAR SIMILARITY ===")
    worst = sorted(results, key=lambda r: r["char_sim"])[:5]
    for r in worst:
        print(f"\n--- {r['filename']} ---")
        print(f"char_sim={r['char_sim']:.3f}, word_f1={r['word_f1']:.3f}")
        print("GT:   ", r["gt"][:200])
        print("PRED: ", r["pred"][:200])


if __name__ == "__main__":
    main()
