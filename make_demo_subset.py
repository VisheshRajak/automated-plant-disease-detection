import argparse
from zipfile import ZipFile
from pathlib import Path
import random
from collections import defaultdict

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zip", required=True)
    p.add_argument("--out", default="demo_data")
    p.add_argument("--per-class", type=int, default=200)
    a = p.parse_args()
    groups = defaultdict(list)
    with ZipFile(a.zip) as z:
        for e in z.infolist():
            parts = e.filename.split("/")
            if len(parts) == 3 and parts[0] == "PlantVillage" and Path(e.filename).suffix.lower() in (".jpg", ".jpeg", ".png"):
                groups[parts[1]].append(e)
        rng = random.Random(42)
        root = Path(a.out).resolve()
        for label, entries in groups.items():
            folder = (root / label).resolve()
            if not folder.is_relative_to(root):
                raise ValueError("Invalid class path")
            folder.mkdir(parents=True, exist_ok=True)
            for e in rng.sample(entries, min(a.per_class, len(entries))):
                (folder / e.filename.split("/")[-1]).write_bytes(z.read(e))
    print(f"Extracted {len(groups)} classes to {root}")

if __name__ == "__main__":
    main()
