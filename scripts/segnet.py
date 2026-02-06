# %%

from pathlib import Path
import numpy as np
import torch
import time
import matplotlib.pyplot as plt

# %%


class Block(torch.nn.Module):
    def __init__(self, in_ch, out_ch):
        super(Block, self).__init__()
        self.conv = torch.nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.norm = torch.nn.BatchNorm2d(out_ch)
        self.activation = torch.nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activation(self.norm(self.conv(x)))


class Encoder(torch.nn.Module):
    def __init__(self, in_ch, out_ch):
        super(Encoder, self).__init__()
        self.block_1 = Block(in_ch, out_ch)
        self.block_2 = Block(out_ch, out_ch)
        self.pool = torch.nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True)

    def forward(self, x):
        return self.pool(self.block_2(self.block_1(x)))


class Decoder(torch.nn.Module):
    def __init__(self, in_ch, out_ch):
        super(Decoder, self).__init__()
        self.unpool = torch.nn.MaxUnpool2d(kernel_size=2, stride=2)
        self.block_1 = Block(in_ch, out_ch)
        self.block_2 = Block(out_ch, out_ch)

    def forward(self, x, indices):
        return self.block_2(self.block_1(self.unpool(x, indices)))


class FullyConnectedSegmenter(torch.nn.Module):
    def __init__(self, in_ch, out_ch):
        super(FullyConnectedSegmenter, self).__init__()
        self.encoder1 = Encoder(in_ch, 32)
        self.encoder2 = Encoder(32, 64)
        self.encoder3 = Encoder(64, 128)
        # self.encoder4 = Encoder(128, 256)

        # self.decoder4 = Decoder(256, 128)
        self.decoder3 = Decoder(128, 64)
        self.decoder2 = Decoder(64, 32)
        self.decoder1 = Decoder(32, out_ch)

    def forward(self, x):
        x1, i1 = self.encoder1(x)
        x2, i2 = self.encoder2(x1)
        x3, i3 = self.encoder3(x2)
        # x4, i4 = self.encoder4(x3)

        # x5 = self.decoder4(x4, i4)
        x6 = self.decoder3(x3, i3)
        x7 = self.decoder2(x6, i2)
        x8 = self.decoder1(x7, i1)

        return x8


# %%

assert torch.cuda.is_available()
device = "cuda"

# %%

processed_data_path = Path("../data/processed")
assert processed_data_path.exists()

data = [np.load(p) for p in (processed_data_path / "train").glob("*.npz")]

x_np = np.stack([d["x"] for d in data], axis=0)
x_np = x_np.astype(np.float32) / 255.0

y_np_2d = np.stack([d["y"] for d in data], axis=0)
y_np = np.zeros([*y_np_2d.shape[:3], 2], dtype=np.float32)
y_np[:, :, :, 0] = y_np_2d == 0
y_np[:, :, :, 1] = y_np_2d != 0

# %%

train_valid_split = 0.8

x_train = x_np[: int(len(x_np) * train_valid_split)]
y_train = y_np[: int(len(y_np) * train_valid_split)]
x_valid = x_np[int(len(x_np) * train_valid_split) :]
y_valid = y_np[int(len(y_np) * train_valid_split) :]

# %%

model = FullyConnectedSegmenter(in_ch=3, out_ch=2).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = torch.nn.CrossEntropyLoss()

# %%

num_epochs = 10
batch_size = 32

train_loss = []
valid_loss = []

for epoch in range(num_epochs):
    print(f"epoch {epoch + 1}/{num_epochs}")

    current_train_loss = []

    for i in range(0, len(x_train), batch_size):
        torch.cuda.empty_cache()

        x_batch = torch.tensor(x_train[i : i + batch_size]).to(device).permute(0, 3, 1, 2)
        y_batch = torch.tensor(y_train[i : i + batch_size]).to(device).permute(0, 3, 1, 2)

        y_pred = model(x_batch)

        loss = loss_fn(y_pred, y_batch)
        current_train_loss.append(loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f" batch {i // batch_size + 1}/{len(x_train) // batch_size}, train_loss: {current_train_loss[-1]:.4f}")

    train_loss.append(np.mean(current_train_loss))

    current_valid_loss = []

    for i in range(0, len(x_valid), batch_size):
        torch.cuda.empty_cache()

        x_batch = torch.tensor(x_valid[i : i + batch_size]).to(device).permute(0, 3, 1, 2)
        y_batch = torch.tensor(y_valid[i : i + batch_size]).to(device).permute(0, 3, 1, 2)

        with torch.no_grad():
            y_pred = model(x_batch)
            loss = loss_fn(y_pred, y_batch)
            current_valid_loss.append(loss.item())

    valid_loss.append(np.mean(current_valid_loss))
    print(f"  valid_loss: {valid_loss[-1]:.4f}")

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

with torch.no_grad():
    x_sample = torch.tensor(x_valid[:8]).to(device).permute(0, 3, 1, 2)
    # y_sample = torch.tensor(y_valid[:8]).to(device).permute(0, 3, 1, 2)

    y_pred = model(x_sample).permute(0, 2, 3, 1).cpu().numpy()
    # y_pred = torch.argmax(y_pred, dim=1).cpu().numpy()

fig, ax = plt.subplots(3, 8, figsize=(16, 6))
for i in range(8):
    ax[0, i].imshow(x_valid[i])
    ax[0, i].axis("off")

    ax[1, i].imshow(y_valid[i, :, :, 1], cmap="gray")
    ax[1, i].axis("off")

    ax[2, i].imshow(y_pred[i, :, :, 1], cmap="gray")
    ax[2, i].axis("off")

fig.show()

# %%
