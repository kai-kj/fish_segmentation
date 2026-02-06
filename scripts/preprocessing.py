# %%

from pathlib import Path
from PIL import Image
import numpy as np
import json

# %%

original_data_path = Path("../data/original")
assert original_data_path.exists()

processed_data_path = Path("../data/processed")
processed_data_path.mkdir(exist_ok=True)

# %%

species = {s: i + 1 for i, s in enumerate(sorted(d.name for d in original_data_path.iterdir() if d.is_dir()))}
species["Background"] = 0

print("species: ")
for s, i in species.items():
    print(f'  {i}: "{s}"')

with open(processed_data_path / "species.json", "w") as f:
    json.dump(species, f, indent=4)


# %%

train_test_split = 0.8

for s in species:
    if s == "Background":
        continue

    print(f'processing species {species[s]} "{s}"')

    xs = sorted(list((original_data_path / s / s).glob("*.png")))
    ys = [(original_data_path / s / f"{s} GT") / x.name for x in xs]

    for i, (x, y) in enumerate(zip(xs, ys)):
        print(f'  [{i + 1}/{len(xs)}] processing "{x}" and "{y}"')

        x_data = np.array(Image.open(x).resize((256, 256)))

        y_data = np.array(Image.open(y).resize((256, 256)))
        y_data = (y_data != 0).astype(np.uint8) * species[s]

        split = "train" if i < int(len(xs) * train_test_split) else "test"

        out_path = processed_data_path / split / f"{species[s]}{i:04d}.npz"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(out_path, x=x_data, y=y_data)

# %%
