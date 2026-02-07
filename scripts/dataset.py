# %%

import json
from pathlib import Path

import numpy as np
from PIL import ImageColor
import torch
import torchvision
import matplotlib.pyplot as plt

# %%


class FishDataset(torch.utils.data.Dataset):
    def __init__(self, data_path, mode="train"):
        data_path = Path(data_path) / mode
        assert data_path.exists()

        self.species = json.load(Path(data_path.parent / "species.json").open())
        self.xs = sorted(list(data_path.glob("*_x.png")))
        self.ys = sorted(list(data_path.glob("*_y.png")))

        assert len(self.xs) == len(self.ys)

    def __len__(self):
        return len(self.xs)

    def __getitem__(self, idx):
        x = torchvision.io.decode_image(self.xs[idx]).float() / 255.0
        y = torchvision.io.decode_image(self.ys[idx]).long()
        return x, y


class SingleClassFishDataset(FishDataset):
    def __getitem__(self, idx):
        x, y = super().__getitem__(idx)

        y_one_hot = torch.zeros(2, y.shape[1], y.shape[2], dtype=torch.float32)
        y_one_hot[0, :, :] = y == 0
        y_one_hot[1, :, :] = y != 0

        return x, y_one_hot


class MultiClassFishDataset(FishDataset):
    def __init__(self, data_path, mode="train"):
        super().__init__(data_path, mode)
        self.colors = [np.array(ImageColor.getrgb(c)) / 255 for c in plt.rcParams["axes.prop_cycle"].by_key()["color"]]

    def __getitem__(self, idx):
        x, y = super().__getitem__(idx)

        y_one_hot = torch.zeros(len(self.species), y.shape[1], y.shape[2], dtype=torch.float32)

        for i in range(len(self.species)):
            y_one_hot[i, :, :] = y == i

        return x, y_one_hot


# %%

if __name__ == "__main__":
    for mode in ["train", "valid", "test"]:
        print("mode:", mode)

        dataset = SingleClassFishDataset("../data/processed", mode=mode)
        print(f"  n_samples: {len(dataset)}")

        x, y = dataset[0]
        print(f"  x: {x.shape}, {x.dtype}")
        print(f"  y: {y.shape}, {y.dtype}")

# %%

if __name__ == "__main__":
    dataset = SingleClassFishDataset("../data/processed", mode="valid")
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True)
    samples = iter(dataloader)

    fig, ax = plt.subplots(2, 8, figsize=(16, 4))

    for i in range(8):
        x, y = next(samples)

        x = x.squeeze(0).permute(1, 2, 0).numpy()
        y = y.squeeze(0).numpy()[1, :, :]

        ax[0, i].imshow(x)
        ax[0, i].axis("off")

        ax[1, i].imshow(y * 255, cmap="gray")
        ax[1, i].axis("off")

    fig.show()

# %%

if __name__ == "__main__":
    dataset = MultiClassFishDataset("../data/processed", mode="valid")
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True)
    samples = iter(dataloader)

    fig, ax = plt.subplots(2, 8, figsize=(16, 4))

    for i in range(8):
        x, y = next(samples)

        x = x.squeeze(0).permute(1, 2, 0).numpy()
        y = y.squeeze(0).numpy().argmax(axis=0)

        y_color = np.zeros_like(x)

        for j in range(len(dataset.species)):
            y_color[y == j] = dataset.colors[j]

        ax[0, i].imshow(x)
        ax[0, i].axis("off")

        ax[1, i].imshow(y_color)
        ax[1, i].axis("off")

    fig.show()

# %%
