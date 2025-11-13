import cv2, numpy as np, re, pytesseract
from unidecode import unidecode
from difflib import SequenceMatcher

# ----------------- CONFIG -----------------
# Tesseract binary (Windows)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# OCR languages: English + French for cosmetics boxes
LANGS = "eng+fra"
# Lines that usually mark the footer—stop the ingredient paragraph before these
STOP_WORDS = (
    "dist.", "distributed by", "made in", "fabrique", "net wt", "poids net",
    "www.", "coverfx", "barcode", "code:", "batch", "lot", "plaza", "boulevard"
)

# Optional dictionaries to bias OCR (each token/pattern per line); leave "" if not used
USER_WORDS    = r"C:\Users\Administrator\PycharmProjects\PythonProject1\user-words.txt"  # e.g. r"C:\data\cosmetics_user_words.txt"
USER_PATTERNS = r""  # e.g. r"C:\data\cosmetics_user_patterns.txt"
# ------------------------------------------


def load_img(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def crop_bottom_band(img):
    """Keep the lower ~55% and trim edges (avoid logos/barcodes/curves)."""
    H, W = img.shape[:2]
    y0 = int(H * 0.45)
    x1 = int(W * 0.06)
    x2 = int(W * 0.90)
    return img[y0:H, x1:x2]


def preprocess(roi_bgr, upscale=4.5):
    """Two high-contrast variants for first pass (normal & inverted)."""
    g = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    g = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8,8)).apply(g)
    g = cv2.GaussianBlur(g, (3,3), 0)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv = cv2.bitwise_not(th)
    k = np.ones((2,2), np.uint8)   # slightly thicken thin strokes
    th  = cv2.morphologyEx(th,  cv2.MORPH_CLOSE, k)
    inv = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, k)
    return [("normal", th), ("inverted", inv)]


def preprocess_gentle(bgr, upscale=4.0):
    """Gentler binarization to preserve spaces for second pass."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    g = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8,8)).apply(g)
    g = cv2.GaussianBlur(g, (3,3), 0)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv = cv2.bitwise_not(th)
    k = np.ones((1,1), np.uint8)   # minimal closing → keep inter-word gaps
    th  = cv2.morphologyEx(th,  cv2.MORPH_CLOSE, k)
    inv = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, k)
    return [("normal", th), ("inverted", inv)]


def tesser_cfg(psm: int) -> str:
    """
    Build a Windows-safe config string.
    - No quotes around whitelist value.
    - Paths for user-words/patterns are quoted (OK on Windows).
    """
    whitelist = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789,.;:()/%-+'"
    parts = [
        f"--oem 1 --psm {psm} --dpi 300 -l {LANGS}",
        "-c preserve_interword_spaces=1",
        "-c textord_heavy_nr=1",
        f"-c tessedit_char_whitelist={whitelist}",
    ]
    if USER_WORDS:
        parts.append(f'--user-words "{USER_WORDS}"')
    if USER_PATTERNS:
        parts.append(f'--user-patterns "{USER_PATTERNS}"')
    return " ".join(parts)


def ocr_with_conf(img_bin, psm):
    cfg = tesser_cfg(psm)
    txt = pytesseract.image_to_string(img_bin, config=cfg)
    d   = pytesseract.image_to_data(img_bin, config=cfg, output_type=pytesseract.Output.DICT)
    words = [t for t in d.get("text", []) if t and t.strip()]
    confs = [int(c) for c,t in zip(d.get("conf",[]), d.get("text",[])) if t and t.strip() and c != -1]
    mean_conf = float(np.mean(confs)) if confs else 0.0
    return txt, mean_conf, words


def score_text(txt, conf, words):
    """Encourage comma-heavy paragraphs and reject tiny reads."""
    n_chars = len(txt.strip())
    n_words = len([w for w in words if w.strip()])
    if n_chars < 40 or n_words < 5:
        return -9999.0
    return conf + 6*(txt.count(',') + txt.count(';')) + n_chars/120.0


def extract_ingredients_block(text: str) -> str:
    # find the last line that contains “ingredients / ingrédients / inci”
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    anchor_idx = None
    for i, ln in enumerate(lines):
        low = ln.lower()
        if ("ingredient" in low) or ("ingrédient" in low) or ("inci" in low):
            anchor_idx = i

    if anchor_idx is None:
        # fallback: paragraph with most commas/semicolons
        paras = [p.strip() for p in re.split(r'\n{2,}', text) if len(p.strip()) > 20]
        if not paras:
            return text
        paras.sort(key=lambda p: (p.count(',') + p.count(';'), len(p)))
        return paras[-1]

    # collect lines AFTER the anchor until we hit a footer-ish line
    buf = []
    for ln in lines[anchor_idx + 1:]:
        low = ln.lower()
        if any(sw in low for sw in STOP_WORDS):
            break
        buf.append(ln)

    block = " ".join(buf)
    block = re.sub(r'\s*([,;])\s*', r'\1 ', block)  # tidy comma/semicolon spacing
    block = re.sub(r'\s{2,}', ' ', block).strip()
    return block

def find_anchor_roi(band_bgr):
    """
    Find the 'INGREDIENTS/INGRÉDIENTS' anchor on the ORIGINAL band (no resizing),
    and return a tight crop BELOW it for the paragraph.
    """
    cfg = tesser_cfg(6)  # decent for word detection
    d = pytesseract.image_to_data(band_bgr, config=cfg, output_type=pytesseract.Output.DICT)

    H, W = band_bgr.shape[:2]
    anchors = []
    for i, w in enumerate(d.get("text", [])):
        if not w:
            continue
        if "ingredient" in w.lower():  # matches ingredients / ingrédients
            x = int(d["left"][i]); y = int(d["top"][i])
            w0 = int(d["width"][i]); h0 = int(d["height"][i])
            anchors.append((x, y, w0, h0))
    if not anchors:
        return None

    # pick the lowest anchor on the page
    ax, ay, aw, ah = max(anchors, key=lambda b: b[1])

    # propose ROI below the anchor
    pad_x = max(2, int(W * 0.02))
    x1 = max(0, ax - pad_x)
    y1 = min(H, ay + int(0.6 * ah))
    x2 = min(W, W - pad_x)
    y2 = min(H, y1 + max(40, int(H * 0.32)))  # at least 40 px high

    # clamp and validate
    w = max(0, x2 - x1)
    h = max(0, y2 - y1)
    if w < 20 or h < 20:
        return None
    return (x1, y1, w, h)
# ---------- light post-correction using your user-words list ----------
def load_vocab(path: str) -> set[str]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return {w.strip().lower() for w in f if w.strip()}
    except Exception:
        return set()

VOCAB = load_vocab(USER_WORDS)

def fuzzy_snap(token: str, vocab: set[str], thresh: float = 0.86) -> str:
    if not vocab or not token or not token.isalpha():
        return token
    tok = token.lower()
    if tok in vocab:
        return tok
    # cheap candidate filter: same first letter
    cands = [w for w in vocab if w and w[0] == tok[0]]
    best, best_score = tok, 0.0
    for w in cands[:5000]:
        s = SequenceMatcher(None, tok, w).ratio()
        if s > best_score:
            best, best_score = w, s
    return best if best_score >= thresh else tok

def _split_outside_parens(text: str):
    """Yield (segment, delim) pairs where delim is ',' or ';' that occurred outside (...) .
       The last item is returned with delim=None."""
    out, buf, depth = [], [], 0
    for ch in text:
        if ch == '(':
            depth += 1
            buf.append(ch)
        elif ch == ')':
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch in ',;' and depth == 0:
            out.append(("".join(buf), ch))
            buf = []
        else:
            buf.append(ch)
    out.append(("".join(buf), None))
    return out

def clean_and_correct(block: str) -> str:
    parts = _split_outside_parens(block)
    fixed_segments = []

    for seg, delim in parts:
        tok = seg.strip()
        if tok:
            # snap each alpha token (keep spaces/hyphens as-is)
            pieces = re.split(r'(\s+|-)', tok)
            pieces = [fuzzy_snap(w, VOCAB) if w.isalpha() else w for w in pieces]
            fixed_segments.append("".join(pieces).strip())
        if delim:
            fixed_segments.append(delim)  # keep delimiter

    text = " ".join(fixed_segments)
    text = text.replace(" ,", ",").replace(" ;", ";")
    text = re.sub(r'\s{2,}', ' ', text).strip()
    return text

def analyze_image(path):
    img  = load_img(path)
    band = crop_bottom_band(img)

    # -------- First pass: broad search --------
    best = None; best_meta = None
    for pol, th in preprocess(band):
        for psm in (4, 5, 6, 7, 11):  # add 5 for uniform block
            txt, conf, words = ocr_with_conf(th, psm)
            sc = score_text(txt, conf, words)
            if (best is None) or (sc > best):
                best = sc
                best_meta = {
                    "polarity": pol, "psm": psm, "conf": conf,
                    "text": txt, "words": len(words), "img_bin": th
                }

    # -------- Second pass: focus on paragraph below 'INGREDIENTS' --------
    # -------- Second pass: focus on paragraph below 'INGREDIENTS' --------
    anchor_roi = find_anchor_roi(band)  # <— pass the color band, not the binarized/upsampled image
    if anchor_roi:
        x, y, w, h = anchor_roi
        tight = band[y:y + h, x:x + w]
        if tight.size > 0:  # extra safety
            best2 = None;
            meta2 = None
            for pol2, th2 in preprocess_gentle(tight):
                for psm in (4, 5, 6):
                    txt2, conf2, words2 = ocr_with_conf(th2, psm)
                    sc2 = score_text(txt2, conf2, words2) + 20
                    if best2 is None or sc2 > best2:
                        best2 = sc2
                        meta2 = {
                            "polarity": pol2, "psm": psm, "conf": conf2,
                            "text": txt2, "words": len(words2)
                        }
            if meta2 and (best2 > best):
                best_meta.update(meta2)

    text  = best_meta["text"]
    block = extract_ingredients_block(text)
    block = clean_and_correct(block)  # snap tokens to your INCI user-words

    return {
        "ocr": {
            "polarity": best_meta["polarity"],
            "psm": best_meta["psm"],
            "mean_conf": round(best_meta["conf"], 1),
            "words": best_meta["words"],
            "full_text": text
        },
        "ingredients_block_guess": block
    }


if __name__ == "__main__":
    IMAGE = r"71nTcJO9qQL-_SL1500__rotate_1-2_jpg.rf.c354e48e430195b42a9a09345e9e53fd.jpg"
    out = analyze_image(IMAGE)
    print("PSM:", out["ocr"]["psm"], "| Polarity:", out["ocr"]["polarity"],
          "| Mean conf:", out["ocr"]["mean_conf"], "| Words:", out["ocr"]["words"])
    print("\n--- OCR (first 500 chars) ---")
    ft = out["ocr"]["full_text"]
    print(ft[:500] + ("..." if len(ft) > 500 else ""))
    print("\n--- Ingredients block guess ---")
    print(out["ingredients_block_guess"][:800])
