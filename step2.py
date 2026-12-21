import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

transform = transforms.ToTensor()
train_ds = datasets.MNIST(root='./data', train=True, download=True, transform=transform)

img, label = train_ds[0]
print("Shape:", img.shape) # [1,28,  28]

top = img[:, :14, :]    
bottom = img[:, 14:, :] 
print("Shape nửa trên:", top.shape)    # [1, 14, 28]
print("Shape nửa dưới:", bottom.shape) # [1, 14, 28]

fig, axes = plt.subplots(1, 3, figsize=(6, 2))
axes[0].imshow(img.squeeze(), cmap='gray'); axes[0].set_title(f'Goc: {label}')
axes[1].imshow(top.squeeze(), cmap='gray'); axes[1].set_title('Tren')
axes[2].imshow(bottom.squeeze(), cmap='gray'); axes[2].set_title('Duoi')
for ax in axes: ax.axis('off')
plt.show()