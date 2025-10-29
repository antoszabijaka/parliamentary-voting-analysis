import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

class Autoencoder(nn.Module):
    def __init__(self, n_features, latent_dim):
        super().__init__()
        hidden1 = max(128, min(512, n_features * 2))
        hidden2 = max(64, latent_dim * 2)
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, latent_dim))
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, n_features))

    def forward(self, x):
        z = self.encoder(x)
        xrec = self.decoder(z)
        return xrec

def get_embeddings_autoencoder(X, latent_dim=50, epochs=100, batch_size=32, seed=None, verbose=0):
    """
    Trenuje autoencoder i zwraca embeddingi z warstwy ukrytej.
    """

    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    n_samples, n_features = X.shape

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Autoencoder(n_features, latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    dataset = TensorDataset(torch.from_numpy(X))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    best_loss = float('inf')
    patience = 10
    wait = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in loader:
            xb = batch[0].to(device)
            optimizer.zero_grad()
            xrec = model(xb)
            loss = criterion(xrec, xb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        avg_loss = total_loss / n_samples
        if verbose:
            print(f"Epoch {epoch+1}/{epochs} loss={avg_loss:.6f}")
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

    model.eval()
    with torch.no_grad():
        X_tensor = torch.from_numpy(X).to(device)
        emb = model.encoder(X_tensor).cpu().numpy()

    return emb.astype('float32')