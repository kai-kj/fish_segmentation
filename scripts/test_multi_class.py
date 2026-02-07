# %%

import torch
import matplotlib.pyplot as plt
import numpy as np
from PIL import ImageColor

from fcn import FullyConvolutionalNetwork
from dataset import MultiClassFishDataset

# %%

assert torch.cuda.is_available()
device = "cuda"

# %%

test_dataset = MultiClassFishDataset("../data/processed", mode="test")
test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=True)

# %%

model_name = "20260207_155451"

model = FullyConvolutionalNetwork(in_ch=3, out_ch=len(test_dataset.species)).to(device)
model.load_state_dict(torch.load(f"../output/{model_name}/model.pt", map_location=device))

# %%

samples = iter(test_dataloader)

colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
colors = [np.array(ImageColor.getrgb(c)) / 255 for c in colors]

with torch.no_grad():
    fig, ax = plt.subplots(3, 8, figsize=(16, 6))
    for i in range(8):
        x, y_true = next(samples)
        y_pred = model(x.to(device)).cpu()

        x = x.squeeze(0).permute(1, 2, 0).numpy()
        y_true = y_true.squeeze(0).numpy().argmax(axis=0)
        y_pred = y_pred.squeeze(0).numpy().argmax(axis=0)

        y_true_color = np.zeros_like(x)
        y_pred_color = np.zeros_like(x)

        for j in range(len(test_dataset.species)):
            y_true_color[y_true == j] = colors[j]
            y_pred_color[y_pred == j] = colors[j]

        ax[0, i].imshow(x)
        ax[0, i].axis("off")

        ax[1, i].imshow(y_true_color)
        ax[1, i].axis("off")

        ax[2, i].imshow(y_pred_color)
        ax[2, i].axis("off")

    fig.show()

# %%
