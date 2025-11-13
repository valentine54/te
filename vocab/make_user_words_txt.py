import pandas as pd
from pathlib import Path

# ---- Input/Output paths ----
EXCEL_PATH = Path("vocab/user_words.xlsx")  # your Excel file with 'Name' column
TXT_PATH = Path("vocab/user-words.txt")  # output path for Tesseract + fuzzy correction


def excel_to_txt(excel_path=EXCEL_PATH, txt_path=TXT_PATH):
    df = pd.read_excel(excel_path)

    # ✅ Pick only the 'Name' column if it exists
    if "Name" in df.columns:
        names = df["Name"].dropna().astype(str)
    else:
        # fallback: take first column
        names = df.iloc[:, 0].dropna().astype(str)

    words = set()
    for cell in names:
        # split on commas, slashes, parentheses, >, %, etc.
        for w in (
                cell.replace("/", " ")
                        .replace(",", " ")
                        .replace(">", " ")
                        .replace("(", " ")
                        .replace(")", " ")
                        .replace("%", " ")
                        .split()
        ):
            w = w.strip().lower()
            if len(w) > 1:
                words.add(w)

    # write out one word per line
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(words)))
    print(f"✅ Wrote {len(words)} unique ingredient terms to {txt_path}")


if __name__ == "__main__":
    excel_to_txt()
