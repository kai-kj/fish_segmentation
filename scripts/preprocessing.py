# %%

from pathlib import Path
import json

from tqdm.auto import tqdm
import numpy as np
from PIL import Image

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

split_ratio = [0.6, 0.2, 0.2]

to_process = []

for s in species:
    if s == "Background":
        continue

    xs = sorted(list((original_data_path / s / s).glob("*.png")))
    ys = sorted(list((original_data_path / s / f"{s} GT").glob("*.png")))
    split = (
        ["train"] * int(len(xs) * split_ratio[0])
        + ["valid"] * int(len(xs) * split_ratio[1])
        + ["test"] * int(len(xs) * split_ratio[2])
    )

    assert len(xs) == len(ys) == len(split)

    to_process.extend(zip([s] * len(xs), xs, ys, split))

for i, (s, x, y, split) in tqdm(list(enumerate(to_process))):
    x = Image.open(x).resize((256, 256))
    y = Image.open(y).resize((256, 256))
    y = Image.fromarray(((np.array(y) != 0) * species[s]).astype(np.uint8))

    out_path_x = processed_data_path / split / f"{i:06d}_x.png"
    out_path_x.parent.mkdir(parents=True, exist_ok=True)

    out_path_y = processed_data_path / split / f"{i:06d}_y.png"
    out_path_y.parent.mkdir(parents=True, exist_ok=True)

    x.save(out_path_x)
    y.save(out_path_y)

# %%
