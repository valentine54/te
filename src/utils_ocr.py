import cv2, numpy as np, re, pytesseract
from unidecode import unidecode
from difflib import SequenceMatcher
from pathlib import Path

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
USER_WORDS    = r"C:\Users\Administrator\PycharmProjects\PythonProject1\vocab\user-words.txt"  # e.g. r"C:\data\cosmetics_user_words.txt"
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
def fix_illumination(bgr, blur=45, eps=1e-6):
    """Illumination correction by dividing by a heavy Gaussian blur (gray world)."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    base = cv2.GaussianBlur(g, (0,0), blur)
    norm = (g / (base + eps)) * 128.0
    norm = np.clip(norm, 0, 255).astype(np.uint8)
    return norm  # grayscale

def deskew_by_hough(bgr, max_deg=7):
    """Estimate slight skew using Hough lines on edges; rotate band back."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    edges = cv2.Canny(gray, 60, 160)
    lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=120)
    if lines is None:
        return bgr, 0.0
    angs = []
    for rho, theta in lines[:,0]:
        a = (theta * 180.0/np.pi) - 90.0
        if -max_deg <= a <= max_deg:
            angs.append(a)
    if not angs:
        return bgr, 0.0
    angle = float(np.median(angs))
    h, w = bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    rot = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255,255,255))
    return rot, angle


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


def preprocess_variants(roi_bgr):
    """
    Generate multiple binarized variants:
      - illumination-corrected first,
      - several upscales,
      - Otsu + Adaptive (various block sizes),
      - both normal and inverted.
    Returns list of (tag, bin_img).
    """
    base = fix_illumination(roi_bgr)  # grayscale already
    variants = []
    for scale in (3.5, 4.5, 5.5):
        g = cv2.resize(base, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        g = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8,8)).apply(g)
        g = cv2.GaussianBlur(g, (3,3), 0)

        # OTSU once per scale
        _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        inv_otsu = cv2.bitwise_not(otsu)
        k = np.ones((2,2), np.uint8)
        variants.append((f"otsu_s{scale}", cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, k)))
        variants.append((f"inv_otsu_s{scale}", cv2.morphologyEx(inv_otsu, cv2.MORPH_CLOSE, k)))

        # Adaptive variants
        for blk, C in ((31,10),(41,12),(51,14)):
            adp = cv2.adaptiveThreshold(g,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY, blk, C)
            adp_inv = cv2.bitwise_not(adp)
            variants.append((f"adp{blk}-{C}_s{scale}",     cv2.morphologyEx(adp,     cv2.MORPH_CLOSE, k)))
            variants.append((f"inv_adp{blk}-{C}_s{scale}", cv2.morphologyEx(adp_inv, cv2.MORPH_CLOSE, k)))
    return variants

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

def preprocess_gentle(bgr, upscale=4.0):
    """
    Gentler binarization for the focused ROI below 'INGREDIENTS'.
    Keeps inter-word gaps to preserve commas/semicolons structure.
    """
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    g = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8,8)).apply(g)
    g = cv2.GaussianBlur(g, (3,3), 0)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv = cv2.bitwise_not(th)
    k = np.ones((1,1), np.uint8)   # minimal closing → keep small gaps
    th  = cv2.morphologyEx(th,  cv2.MORPH_CLOSE, k)
    inv = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, k)
    return [("normal", th), ("inverted", inv)]

def analyze_image(path):
    img  = load_img(path)
    band = crop_bottom_band(img)
    band, angle_deg = deskew_by_hough(band)

    # -------- First pass: broad search --------
    best = None
    best_meta = None
    for tag, th in preprocess_variants(band):
        for psm in (4, 5, 6, 7, 11, 12, 13):
            txt, conf, words = ocr_with_conf(th, psm)
            sc = score_text(txt, conf, words)
            if (best is None) or (sc > best):
                best = sc
                best_meta = {
                    "variant": tag, "polarity": "bin", "psm": psm, "conf": conf,
                    "text": txt, "words": len(words), "img_bin": th
                }

    # Safety: if nothing passed the tiny-read gate, fall back to the highest-confidence
    if best_meta is None:
        # try a simple single variant as a last resort
        for psm in (6, 4):
            txt, conf, words = ocr_with_conf(cv2.cvtColor(band, cv2.COLOR_BGR2GRAY), psm)
            best_meta = {"variant": "fallback_gray", "polarity": "bin", "psm": psm,
                         "conf": conf, "text": txt, "words": len(words)}
            break

    # -------- Second pass: focus on paragraph below 'INGREDIENTS' --------
    anchor_roi = find_anchor_roi(band)
    if anchor_roi:
        x, y, w, h = anchor_roi
        tight = band[y:y + h, x:x + w]
        if tight.size > 0:
            best2 = None
            meta2 = None
            for pol2, th2 in preprocess_gentle(tight):
                for psm in (4, 5, 6):
                    txt2, conf2, words2 = ocr_with_conf(th2, psm)
                    sc2 = score_text(txt2, conf2, words2) + 20  # bias to focused ROI
                    if best2 is None or sc2 > best2:
                        best2 = sc2
                        meta2 = {
                            "variant": "focused", "polarity": pol2, "psm": psm,
                            "conf": conf2, "text": txt2, "words": len(words2)
                        }
            if meta2 and (best is None or best2 > best):
                best_meta = meta2

    text  = best_meta["text"]
    block = extract_ingredients_block(text)
    block = clean_and_correct(block)

    return {
        "deskew_angle_deg": round(float(angle_deg), 2),
        "ocr": {
            "variant": best_meta.get("variant", ""),
            "polarity": best_meta.get("polarity", ""),
            "psm": best_meta.get("psm", ""),
            "mean_conf": round(best_meta.get("conf", 0.0), 1),
            "words": best_meta.get("words", 0),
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
