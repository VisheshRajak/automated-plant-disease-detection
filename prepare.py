import argparse
from pathlib import Path
from zipfile import ZipFile

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zip", required=True)
    p.add_argument("--out", default="data")
    a = p.parse_args()
    root = Path(a.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    count = 0
    with ZipFile(a.zip) as archive:
        for entry in archive.infolist():
            if entry.is_dir() or Path(entry.filename).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            # The supplied archive also contains a nested copy of PlantVillage.
            parts = entry.filename.replace("\\", "/").split("/")
            if len(parts) != 3 or parts[0] != "PlantVillage":
                continue
            dest = (root / entry.filename).resolve()
            if not dest.is_relative_to(root):
                raise ValueError("Invalid archive path")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as src, dest.open("wb") as dst:
                import shutil
                shutil.copyfileobj(src, dst)
            count += 1
    print(f"Extracted {count} images into {root}")

if __name__ == "__main__":
    main()
