# %%

from pathlib import Path
import time

import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

from fcn import FullyConvolutionalNetwork
from dataset import SingleClassFishDataset

# %%

assert torch.cuda.is_available()
device = "cuda"

# %%

batch_size = 32

train_dataset = SingleClassFishDataset("../data/processed", mode="train")
train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

valid_dataset = SingleClassFishDataset("../data/processed", mode="valid")
valid_dataloader = torch.utils.data.DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)

# %%

model = FullyConvolutionalNetwork(in_ch=3, out_ch=2).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = torch.nn.CrossEntropyLoss()

# %%

num_epochs = 16
train_loss = []
valid_loss = []

print("Training")

for epoch in tqdm(range(num_epochs), desc="Epochs"):
    print(f"Epoch {epoch + 1}/{num_epochs}")

    current_train_loss = []

    for i, (x_batch, y_batch) in tqdm(enumerate(train_dataloader), total=len(train_dataloader), desc="Train"):
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        y_pred = model(x_batch)

        loss = loss_fn(y_pred, y_batch)
        current_train_loss.append(loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # print(f"    [{i + 1}/{len(train_dataloader)}] loss: {current_train_loss[-1]:.4f}")

    train_loss.append(np.mean(current_train_loss))

    current_valid_loss = []

    with torch.no_grad():
        for i, (x_batch, y_batch) in tqdm(enumerate(valid_dataloader), total=len(valid_dataloader), desc="Valid"):
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            y_pred = model(x_batch)

            loss = loss_fn(y_pred, y_batch)
            current_valid_loss.append(loss.item())

            # print(f"    [{i + 1}/{len(valid_dataloader)}] loss: {current_valid_loss[-1]:.4f}")

    valid_loss.append(np.mean(current_valid_loss))

    print(f"Train loss: {train_loss[-1]:.4f}")
    print(f"Valid loss: {valid_loss[-1]:.4f}")

print("Done")

# %%

output_path = Path("../output")
output_path.mkdir(exist_ok=True)

model_path = output_path / time.strftime("%Y%m%d_%H%M%S")
model_path.mkdir(exist_ok=False)

torch.save(model.state_dict(), model_path / "model.pt")
np.savez(model_path / "loss.npz", train_loss=train_loss, valid_loss=valid_loss)

# %%

fig, ax = plt.subplots()
ax.plot(train_loss, label="train")
ax.plot(valid_loss, label="valid")
ax.set_xlabel("epoch")
ax.set_ylabel("loss")
ax.legend()

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.show()

# %%
