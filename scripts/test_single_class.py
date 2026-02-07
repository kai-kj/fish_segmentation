# %%

import torch
import matplotlib.pyplot as plt

from fcn import FullyConvolutionalNetwork
from dataset import SingleClassFishDataset

# %%

assert torch.cuda.is_available()
device = "cuda"

# %%

test_dataset = SingleClassFishDataset("../data/processed", mode="test")
test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=True)

# %%

model_name = "20260207_143841"

model = FullyConvolutionalNetwork(in_ch=3, out_ch=2).to(device)
model.load_state_dict(torch.load(f"../output/{model_name}/model.pt", map_location=device))

# %%

samples = iter(test_dataloader)

with torch.no_grad():
    fig, ax = plt.subplots(3, 8, figsize=(16, 6))
    for i in range(8):
        x, y_true = next(samples)
        y_pred = model(x.to(device)).cpu()

        x = x.squeeze(0).permute(1, 2, 0).numpy()
        y_true = y_true.squeeze(0).numpy()[1, :, :]
        y_pred = y_pred.squeeze(0).numpy().argmax(axis=0)

        ax[0, i].imshow(x)
        ax[0, i].axis("off")

        ax[1, i].imshow(y_true, cmap="gray")
        ax[1, i].axis("off")

        ax[2, i].imshow(y_pred, cmap="gray")
        ax[2, i].axis("off")

    fig.show()

# %%
