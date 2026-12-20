import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

class PoseClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, d_model: int = 256):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=512, dropout=0.2, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(0.3), nn.Linear(d_model, num_classes))

    def forward(self, x):  # x: (B, T, F) normalized MediaPipe features
        h = self.encoder(self.proj(x))
        return self.head(h.mean(dim=1))

def train_epoch(model, loader, opt, loss_fn, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Replace dummy tensors with video-grouped train/val .npz landmark arrays
    x_tr = torch.randn(256, 48, 150)
    y_tr = torch.randint(0, 50, (256,))
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=32, shuffle=True)
    model = PoseClassifier(input_dim=150, num_classes=50).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    for epoch in range(1, 6):
        loss, acc = train_epoch(model, loader, opt, loss_fn, device)
        print(f"epoch={epoch} loss={loss:.4f} train_acc={acc:.3f}")
