import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# 1. Dữ liệu
transform = transforms.ToTensor()
train_ds = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
loader = DataLoader(train_ds, batch_size=128, shuffle=True)

# 2. Encoder dùng chung
class Encoder(nn.Module):
    def __init__(self, emb_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, emb_dim)
        )
    def forward(self, x):
        z = self.net(x)
        return F.normalize(z, dim=1)  # <-- Chuẩn hóa L2, chống co về 0

# 3. Predictor
class Predictor(nn.Module):
    def __init__(self, emb_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, emb_dim)
        )
    def forward(self, z):
        return F.normalize(self.net(z), dim=1)

enc = Encoder()
predictor = Predictor()

optimizer = torch.optim.Adam(
    list(enc.parameters()) + list(predictor.parameters()),
    lr=1e-3
)

losses = []
for epoch in range(3):
    total_loss = 0
    for imgs, _ in loader:
        top = imgs[:, :, :14, :]
        bottom = imgs[:, :, 14:, :]

        z_top = enc(top)
        with torch.no_grad():
            z_bottom = enc(bottom)  

        z_pred = predictor(z_top)
        loss = F.mse_loss(z_pred, z_bottom)

        std_loss = torch.mean(F.relu(0.1 - z_top.std(dim=0))).mean()

        total = loss + 0.5 * std_loss

        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        total_loss += total.item()

    avg = total_loss / len(loader)
    losses.append(avg)
    print(f"Epoch {epoch+1}, loss = {avg:.4f}")

plt.plot(losses, marker='o')
plt.title("JEPA mini - Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()

# PCA
imgs, labels = next(iter(loader))
top = imgs[:, :, :14, :]
with torch.no_grad():
    z = enc(top).numpy()

z2d = PCA(n_components=2).fit_transform(z)
plt.figure(figsize=(6,5))
plt.scatter(z2d[:,0], z2d[:,1], c=labels.numpy(), cmap='tab10', s=10)
plt.colorbar(label='digit')
plt.title("Embedding nua tren")
plt.show()