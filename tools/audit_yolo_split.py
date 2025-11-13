# tools/audit_yolo_split.py
from pathlib import Path

DATA = Path("roboflow")  # root of your downloaded dataset (not the filtered one)
YAML = DATA / "dataset.yaml"

# Read class names from yaml
import yaml
names = yaml.safe_load(YAML.read_text())["names"]
cls2id = {n: i for i, n in enumerate(names)}
want = "Cosmetic-Ingredients"
print("Classes:", names)
print(f"Target class '{want}' id =", cls2id.get(want, None))

def count(split):
    lbl_dir = DATA / split / "labels"
    imgs_dir = DATA / split / "images"
    lbls = sorted(lbl_dir.glob("*.txt"))
    keep, total, missing_files, with_class = 0, 0, [], []
    want_id = cls2id[want]
    for p in lbls:
        total += 1
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        has = any((ln.split()[0] == str(want_id)) for ln in lines)
        if has:
            keep += 1
            with_class.append(p.stem)
        # sanity: image exists?
        img_exists = any((imgs_dir/(p.stem+ext)).exists() for ext in (".jpg",".jpeg",".png",".webp",".bmp"))
        if not img_exists:
            missing_files.append(p.stem)
    print(f"[{split}] label files: {total}, with '{want}': {keep}, missing images: {len(missing_files)}")
    return set(with_class)

train_set = count("train")
valid_set = count("valid")
print("Examples in train with class:", list(sorted(train_set))[:10])
