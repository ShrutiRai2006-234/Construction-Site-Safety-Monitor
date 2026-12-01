"""PyTorch models: ResNet-style PPE crop classifier, conditional VAE, LSTM event model, Grad-CAM."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride, bn):
        super().__init__()
        N = nn.BatchNorm2d if bn else (lambda c: nn.Identity())
        self.c1, self.b1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=not bn), N(cout)
        self.c2, self.b2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=not bn), N(cout)
        self.skip = nn.Sequential() if stride == 1 and cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=not bn), N(cout))

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.skip(x))


class PPENet(nn.Module):
    """Small ResNet for 64x64 PPE crops -> {helmet, no_helmet, vest, no_vest}."""
    def __init__(self, n_classes=4, bn=True, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1), nn.BatchNorm2d(32) if bn else nn.Identity(), nn.ReLU())
        self.layers = nn.Sequential(ResBlock(32, 32, 1, bn), ResBlock(32, 64, 2, bn), ResBlock(64, 128, 2, bn), ResBlock(128, 128, 2, bn))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.layers(self.stem(x)))


def preprocess(x_uint8):
    return x_uint8.float() / 255.0 * 2 - 1


def grad_cam(model, x, cls=None):
    """Grad-CAM on the last residual block. x: (1,3,64,64) preprocessed. Returns (cam HxW in [0,1], class, prob)."""
    model.eval(); feats = {}
    h = model.layers[-1].register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    logits = model(x); h.remove()
    cls = int(logits.argmax()) if cls is None else cls
    A = feats["a"]; g = torch.autograd.grad(logits[0, cls], A)[0]
    cam = F.relu((g.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True))
    cam = F.interpolate(cam, x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach(), cls, float(logits.detach().softmax(1)[0, cls])


class CVAE(nn.Module):
    """Conditional VAE on 64x64 crops; condition = one-hot class."""
    def __init__(self, n_classes=4, z=16):
        super().__init__()
        self.nc, self.z = n_classes, z
        self.enc = nn.Sequential(nn.Conv2d(3 + n_classes, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
                                 nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(), nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(), nn.Flatten())
        self.mu, self.logvar = nn.Linear(256 * 16, z), nn.Linear(256 * 16, z)
        self.fc = nn.Linear(z + n_classes, 256 * 16)
        self.dec = nn.Sequential(nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
                                 nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Tanh())

    def encode(self, x, y):
        oh = F.one_hot(y, self.nc).float()[:, :, None, None].expand(-1, -1, *x.shape[-2:])
        h = self.enc(torch.cat([x, oh], 1)); return self.mu(h), self.logvar(h)

    def decode(self, z, y):
        return self.dec(self.fc(torch.cat([z, F.one_hot(y, self.nc).float()], 1)).view(-1, 256, 4, 4))

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()  # reparameterisation trick
        return self.decode(z, y), mu, logvar


def vae_loss(recon, x, mu, logvar, beta=1.0):
    rec = F.mse_loss(recon, x, reduction="sum") / len(x)
    kl = -0.5 * torch.sum(1 + logvar - mu ** 2 - logvar.exp()) / len(x)
    return rec + beta * kl, rec, kl


class EventLSTM(nn.Module):
    """Per-frame unsafe-event probability from a sequence of track features. 2-layer (deep) LSTM."""
    def __init__(self, n_feat, hidden=64, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, layers, batch_first=True, dropout=0.1)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, state=None):
        h, state = self.lstm(x, state)
        return self.out(h).squeeze(-1), state
