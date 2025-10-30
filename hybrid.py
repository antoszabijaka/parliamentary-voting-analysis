import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
#   MODEL: Hybrid Autoencoder + Classifier
# ============================================================

class HybridAE(nn.Module):
    def __init__(self, n_features, latent_dim, num_classes=4):
        super().__init__()

        hidden1 = max(128, min(512, n_features * 2))
        hidden2 = max(64, latent_dim * 2)

        # ===== Encoder =====
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, latent_dim),
            nn.ReLU()
        )

        # ===== Decoder =====
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, n_features)
        )

        # ===== Classifier head =====
        self.classifier = nn.Linear(latent_dim, num_classes)


    def forward(self, x):
        z = self.encoder(x)         # latent embedding
        xrec = self.decoder(z)      # reconstruction
        logits = self.classifier(z) # class prediction
        return logits, xrec, z


# ============================================================
#   TRAINING
# ============================================================

def train_hybrid(
    X, y,
    latent_dim=50,
    alpha=1.0, beta=1.0,   # weights for CE and MSE
    epochs=100,
    batch_size=32,
    seed=None,
    verbose=0
):

    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    n_samples, n_features = X.shape
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = HybridAE(n_features, latent_dim).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()

    dataset = TensorDataset(
        torch.from_numpy(X).float(),
        torch.from_numpy(y).long()
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    best_loss = float('inf')
    best_state = None
    patience = 10
    wait = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)

            logits, xrec, _ = model(xb)

            loss_class = ce_loss(logits, yb)     # classification loss
            loss_recon = mse_loss(xrec, xb)      # reconstruction loss

            loss = alpha * loss_class + beta * loss_recon

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * xb.size(0)

        avg_loss = total_loss / n_samples

        if verbose:
            print(f"Epoch {epoch+1}/{epochs}, loss={avg_loss:.6f}")

        # early stopping
        if avg_loss + 1e-12 < best_loss:
            best_loss = avg_loss
            wait = 0
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                if verbose:
                    print("Early stopping")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model



# ============================================================
#   GET EMBEDDINGS
# ============================================================

def get_embeddings(model, X):
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        X_tensor = torch.from_numpy(X).float().to(device)
        _, _, z = model(X_tensor)
    return z.cpu().numpy().astype('float32')



# ============================================================
#   PREDICTION
# ============================================================

def predict(model, X):
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        X_tensor = torch.from_numpy(X).float().to(device)
        logits, _, _ = model(X_tensor)
        pred = torch.argmax(logits, dim=1)
    return pred.cpu().numpy()
