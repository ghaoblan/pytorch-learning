import torch
import torch.nn as nn

x = torch.linspace(-1, 1, 100). 
y = 2 * x + 1 + 0.1 * torch.randn_like(x)

model = nn.Linear(1, 1)

lost_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr = 0.1)

for epoch in range(100):
    pred = model(x)
    loss = lost_fn(pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 20 == 0:
        print(f"Epoch {epoch:3d}, loss = {loss.item():.4f}")

print("\nketqua")
print("w (w):", model.weight.item())
print("b (b):  ", model.bias.item())