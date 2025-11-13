from pathlib import Path
import shutil, re

DATASET = Path("roboflow")
TARGET  = Path("roboflow_filtered")
CLASS_NAME = "Cosmetic-Ingredients"   # <-- your class

def read_class_id(dataset_yaml: Path, name: str) -> int:
    txt = dataset_yaml.read_text(encoding="utf-8")
    m = re.search(r"names:\s*\[([^\]]+)\]", txt)
    if not m:
        raise RuntimeError("could not parse names[] from dataset.yaml")
    names = [x.strip().strip("'\"") for x in m.group(1).split(",")]
    if name not in names:
        raise RuntimeError(f"class '{name}' not found in names={names}")
    return names.index(name), names

def keep_if_has_class(lbl_txt: Path, class_id: int) -> bool:
    if not lbl_txt.exists():
        return False
    for line in lbl_txt.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 5 and int(float(parts[0])) == class_id:
            return True
    return False

def copy_pair(img: Path, lbl: Path, dst_img: Path, dst_lbl: Path):
    dst_img.parent.mkdir(parents=True, exist_ok=True)
    dst_lbl.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(img, dst_img)
    if lbl.exists():
        shutil.copy2(lbl, dst_lbl)

def main():
    class_id, names = read_class_id(DATASET/"dataset.yaml", CLASS_NAME)
    print(f"Class '{CLASS_NAME}' has id={class_id}. All names: {names}")

    for split in ["train","valid","test"]:
        img_dir = DATASET/split/"images"
        lbl_dir = DATASET/split/"labels"
        if not img_dir.exists():
            continue
        kept = 0
        for img in img_dir.glob("*.*"):
            lbl = lbl_dir / (img.stem + ".txt")
            if keep_if_has_class(lbl, class_id):
                dst_img = TARGET/split/"images"/img.name
                dst_lbl = TARGET/split/"labels"/lbl.name
                copy_pair(img, lbl, dst_img, dst_lbl)
                kept += 1
        print(f"[{split}] kept {kept} images with class '{CLASS_NAME}'")

    # write a new dataset.yaml pointing to filtered set
    (TARGET/"dataset.yaml").write_text(
f"""path: {TARGET.as_posix()}
train: train/images
val: valid/images
test: test/images

names: {names}
""", encoding="utf-8")
    print("Wrote", TARGET/"dataset.yaml")

if __name__ == "__main__":
    main()
