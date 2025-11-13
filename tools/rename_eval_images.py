import os
from pathlib import Path

# Folder where your images are
IMG_DIR = Path("eval/images/clear")

# Allowed image extensions
EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def main():
    if not IMG_DIR.exists():
        print(f"Folder not found: {IMG_DIR}")
        return

    files = sorted([
        f for f in IMG_DIR.iterdir()
        if f.suffix.lower() in EXTS and f.is_file()
    ])

    if not files:
        print("No image files found.")
        return

    print(f"Found {len(files)} images. Renaming…")

    # Rename: img001.jpg, img002.jpg, ...
    for i, file in enumerate(files, start=1):
        new_name = f"img{i:03d}{file.suffix.lower()}"
        new_path = IMG_DIR / new_name

        print(f"{file.name} → {new_name}")
        file.rename(new_path)

    print("\nDone! Images renamed successfully.")

if __name__ == "__main__":
    main()
