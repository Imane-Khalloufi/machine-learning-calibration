"""Étape 5b. Le même réseau avec PyTorch, qui calcule les gradients tout seul."""
import torch
from torch import nn
from donnees import Xn, Yn, ent, test, mY, sY, rmse

Xt, Yt = torch.tensor(Xn, dtype=torch.float32), torch.tensor(Yn, dtype=torch.float32)

torch.manual_seed(0)
reseau = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1))
descente = torch.optim.SGD(reseau.parameters(), lr=0.1)

for epoque in range(200):
    for groupe in descente.param_groups:
        groupe["lr"] = 0.1 * (1 - 0.95 * epoque / 200)     # le pas diminue petit à petit
    ordre = torch.randperm(2000)
    for debut in range(0, 2000, 32):
        i = ordre[debut:debut + 32]
        descente.zero_grad()
        c = ((reseau(Xt[i]) - Yt[i]) ** 2).mean()
        c.backward()
        descente.step()

with torch.no_grad():
    prevu_pytorch = reseau(Xt[test]).numpy() * sY + mY

if __name__ == "__main__":
    print(f"PyTorch : {rmse(prevu_pytorch):.2f}° sur le test, "
          f"{sum(p.numel() for p in reseau.parameters())} paramètres")
