import torch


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


class FullyConvolutionalNetwork(torch.nn.Module):
    def __init__(self, in_ch, out_ch, layer_depths=[32, 64, 128]):
        super(FullyConvolutionalNetwork, self).__init__()

        self.encoder1 = Encoder(in_ch, 32)
        self.encoder2 = Encoder(32, 64)
        self.encoder3 = Encoder(64, 128)
        self.encoder4 = Encoder(128, 256)

        self.decoder4 = Decoder(256, 128)
        self.decoder3 = Decoder(128, 64)
        self.decoder2 = Decoder(64, 32)
        self.decoder1 = Decoder(32, out_ch)

    def forward(self, x):
        x1, i1 = self.encoder1(x)
        x2, i2 = self.encoder2(x1)
        x3, i3 = self.encoder3(x2)
        x4, i4 = self.encoder4(x3)

        x5 = self.decoder4(x4, i4)
        x6 = self.decoder3(x5, i3)
        x7 = self.decoder2(x6, i2)
        x8 = self.decoder1(x7, i1)

        return x8
