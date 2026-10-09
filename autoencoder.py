import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def _prepare_input_data(X):
    X = np.asarray(X, dtype=np.float32)
    return X


class Autoencoder(nn.Module):
    def __init__(self, n_features, latent_dim):
        super().__init__()
        
        # Enkoder przechodzi BEZPOŚREDNIO z 1500 do np. 2 lub 8 wymiarów
        self.encoder = nn.Sequential(
            nn.Dropout(0.4),  # BARDZO WAŻNE: Ukrywa 40% głosowań w każdej epoce (Denoising effect)
            nn.Linear(n_features, latent_dim),
            nn.Tanh()       # Nieliniowość pozwalająca na zakrzywienie przestrzeni politologicznej
        )
        
        # Dekoder wraca bezpośrednio z przestrzeni utajonej do 1500 wymiarów
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, n_features)
        )
        self.n_features = n_features

    def forward(self, x):
        z = self.encoder(x)
        logits = self.decoder(z)
        return logits


def get_embeddings_autoencoder(
    X,
    latent_dim=8,
    epochs=100,
    batch_size=32,
    seed=None,
    verbose=0,
    validation_split=0.15,
):

    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    X = _prepare_input_data(X)
    n_samples, n_features = X.shape

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_val = int(validation_split * n_samples) if validation_split and n_samples > 1 else 0

    idx = np.random.permutation(n_samples)
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]

    X_train = X[train_idx]
    X_val = X[val_idx]

    model = Autoencoder(n_features, latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()

    train_dataset = TensorDataset(torch.from_numpy(X_train).float())
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    val_dataset = TensorDataset(torch.from_numpy(X_val).float())
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    best_val_loss = float("inf")
    patience = 10
    wait = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for (xb,) in train_loader:
            xb = xb.to(device)
            optimizer.zero_grad()

            logits = model(xb)
            loss = criterion(logits, xb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)

        train_loss = total_loss / max(len(train_idx), 1)
        model.eval()

        with torch.no_grad():
            train_eval_losses = []
            for (xb,) in train_loader:
                xb = xb.to(device)
                logits = model(xb)
                loss = criterion(logits, xb)
                train_eval_losses.append(loss.item())
            train_eval_loss = float(np.mean(train_eval_losses)) if train_eval_losses else float("inf")

        if val_loader is not None:
            with torch.no_grad():
                val_losses = []
                for (xb,) in val_loader:
                    xb = xb.to(device)
                    logits = model(xb)
                    loss = criterion(logits, xb)
                    val_losses.append(loss.item())
                val_loss = float(np.mean(val_losses)) if val_losses else float("inf")
        else:
            val_loss = None

        if verbose and (epoch + 1) % 10 == 0:
            if val_loss is not None:
                print(
                    f"Epoch {epoch+1}/{epochs} | train_loss = {train_loss:.6f} "
                    f"| train_eval_loss = {train_eval_loss:.6f} | val_loss = {val_loss:.6f}"
                )
            else:
                print(
                    f"Epoch {epoch+1}/{epochs} | train_loss = {train_loss:.6f} "
                    f"| train_eval_loss = {train_eval_loss:.6f}"
                )

        if val_loss is not None:
            if val_loss + 1e-12 < best_val_loss:
                best_val_loss = val_loss
                wait = 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    if verbose:
                        print("Early stopping!")
                    break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        X_tensor = torch.from_numpy(X).float().to(device)
        emb = model.encoder(X_tensor).cpu().numpy()

    return emb.astype("float32")
