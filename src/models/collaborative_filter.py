"""
Matrix Factorisation model for collaborative filtering.

Implements an embedding-based collaborative filter using PyTorch,
learning latent user and content representations from implicit
feedback (watch completion ratios). This is the primary candidate
generation model in Sky's recommendation pipeline.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class InteractionDataset(Dataset):
    """Dataset of user-content interactions for training."""

    def __init__(self, user_ids: np.ndarray, content_ids: np.ndarray, ratings: np.ndarray):
        self.user_ids = torch.LongTensor(user_ids)
        self.content_ids = torch.LongTensor(content_ids)
        self.ratings = torch.FloatTensor(ratings)

    def __len__(self) -> int:
        return len(self.ratings)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.user_ids[idx], self.content_ids[idx], self.ratings[idx]


class MatrixFactorisationModel(nn.Module):
    """
    Neural matrix factorisation with user and content embeddings.

    Architecture:
    - User embedding (n_users x embedding_dim)
    - Content embedding (n_content x embedding_dim)
    - User bias + Content bias + Global bias
    - Dot product scoring with bias terms
    """

    def __init__(self, n_users: int, n_content: int, embedding_dim: int = 64):
        super().__init__()
        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.content_embedding = nn.Embedding(n_content, embedding_dim)
        self.user_bias = nn.Embedding(n_users, 1)
        self.content_bias = nn.Embedding(n_content, 1)
        self.global_bias = nn.Parameter(torch.zeros(1))

        # Xavier initialisation for stable training
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.content_embedding.weight)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.content_bias.weight)

    def forward(self, user_ids: torch.Tensor, content_ids: torch.Tensor) -> torch.Tensor:
        user_emb = self.user_embedding(user_ids)
        content_emb = self.content_embedding(content_ids)

        # Dot product + biases
        dot = (user_emb * content_emb).sum(dim=1)
        u_bias = self.user_bias(user_ids).squeeze()
        c_bias = self.content_bias(content_ids).squeeze()

        return torch.sigmoid(dot + u_bias + c_bias + self.global_bias)

    def get_user_embedding(self, user_id: int) -> np.ndarray:
        """Get learned embedding for a user."""
        with torch.no_grad():
            return self.user_embedding(torch.LongTensor([user_id])).numpy().flatten()

    def get_content_embedding(self, content_id: int) -> np.ndarray:
        """Get learned embedding for a content item."""
        with torch.no_grad():
            return self.content_embedding(torch.LongTensor([content_id])).numpy().flatten()


class MatrixFactorisation:
    """
    High-level interface for training and inference with the
    matrix factorisation collaborative filter.
    """

    def __init__(
        self,
        embedding_dim: int = 64,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        epochs: int = 20,
        batch_size: int = 1024,
    ):
        self.embedding_dim = embedding_dim
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.user_map = {}
        self.content_map = {}

    def fit(self, user_ids: np.ndarray, content_ids: np.ndarray, ratings: np.ndarray) -> dict:
        """
        Train the model on user-content interaction data.

        Args:
            user_ids: Array of user identifiers
            content_ids: Array of content identifiers
            ratings: Array of implicit ratings (completion ratios)

        Returns:
            Training history with loss per epoch
        """
        # Build ID mappings
        unique_users = np.unique(user_ids)
        unique_content = np.unique(content_ids)
        self.user_map = {uid: idx for idx, uid in enumerate(unique_users)}
        self.content_map = {cid: idx for idx, cid in enumerate(unique_content)}

        mapped_users = np.array([self.user_map[u] for u in user_ids])
        mapped_content = np.array([self.content_map[c] for c in content_ids])

        dataset = InteractionDataset(mapped_users, mapped_content, ratings)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model = MatrixFactorisationModel(
            n_users=len(unique_users),
            n_content=len(unique_content),
            embedding_dim=self.embedding_dim,
        )

        optimiser = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        criterion = nn.MSELoss()

        history = {"loss": []}
        self.model.train()

        for epoch in range(self.epochs):
            epoch_loss = 0.0
            n_batches = 0

            for batch_users, batch_content, batch_ratings in loader:
                optimiser.zero_grad()
                predictions = self.model(batch_users, batch_content)
                loss = criterion(predictions, batch_ratings)
                loss.backward()
                optimiser.step()
                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / n_batches
            history["loss"].append(avg_loss)

        return history

    def recommend(self, user_id: str, top_k: int = 10, exclude: set | None = None) -> list[tuple[str, float]]:
        """
        Generate top-K content recommendations for a user.

        Args:
            user_id: User identifier
            top_k: Number of recommendations
            exclude: Content IDs to exclude (already watched)

        Returns:
            List of (content_id, score) tuples
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        if user_id not in self.user_map:
            return []

        exclude = exclude or set()
        self.model.eval()

        user_idx = torch.LongTensor([self.user_map[user_id]])
        reverse_content_map = {v: k for k, v in self.content_map.items()}

        scores = []
        with torch.no_grad():
            for content_id, content_idx in self.content_map.items():
                if content_id in exclude:
                    continue
                content_tensor = torch.LongTensor([content_idx])
                score = self.model(user_idx, content_tensor).item()
                scores.append((content_id, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def get_similar_content(self, content_id: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Find content similar to the given item using embedding cosine similarity."""
        if self.model is None or content_id not in self.content_map:
            return []

        target_idx = self.content_map[content_id]
        target_emb = self.model.get_content_embedding(target_idx)
        target_emb = target_emb / (np.linalg.norm(target_emb) + 1e-8)

        similarities = []
        for cid, cidx in self.content_map.items():
            if cid == content_id:
                continue
            emb = self.model.get_content_embedding(cidx)
            emb = emb / (np.linalg.norm(emb) + 1e-8)
            sim = float(np.dot(target_emb, emb))
            similarities.append((cid, sim))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
