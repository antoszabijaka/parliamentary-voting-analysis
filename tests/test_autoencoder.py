import numpy as np

from autoencoder import get_embeddings_autoencoder


def test_autoencoder_accepts_validation_split_and_returns_embeddings():
    X = np.random.randn(40, 8).astype(np.float32)

    emb = get_embeddings_autoencoder(
        X,
        latent_dim=4,
        epochs=3,
        batch_size=8,
        seed=0,
        validation_split=0.2,
        verbose=0,
    )

    assert emb.shape == (40, 4)
    assert emb.dtype == np.float32


def test_autoencoder_with_zero_validation_split_trains_without_validation():
    X = np.random.randn(40, 8).astype(np.float32)

    emb = get_embeddings_autoencoder(
        X,
        latent_dim=4,
        epochs=3,
        batch_size=8,
        seed=0,
        validation_split=0.0,
        verbose=0,
    )

    assert emb.shape == (40, 4)
    assert emb.dtype == np.float32
