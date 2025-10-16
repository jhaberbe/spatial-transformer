import torch
from torch import nn
from nflows.flows import Flow
from nflows.distributions.normal import StandardNormal
from nflows.transforms.base import CompositeTransform
from nflows.transforms.autoregressive import MaskedAffineAutoregressiveTransform


import torch
from torch import nn
from torch.distributions import Normal, kl_divergence

class SpatialTransformerFlow(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        n_heads: int = 8,
        n_layers: int = 4,
        n_neighbors: int = 30,
        n_transforms: int = 4,
        hidden_dim: int = 64,
        kl_beta: float = 1.0
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.n_neighbors = n_neighbors
        self.kl_beta = kl_beta

        # [CLS] token
        self.cls_token = nn.Parameter(torch.randn(1, 1, embedding_dim))

        # Learnable positional encoding
        self.positional_enc = nn.Parameter(
            torch.randn(1, n_neighbors + 2, embedding_dim)
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=n_heads,
            dim_feedforward=embedding_dim * 4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Flow
        self.flow = self._build_flow(embedding_dim, n_transforms, hidden_dim)

        # Variational heads
        self.to_mu = nn.Linear(embedding_dim, embedding_dim)
        self.to_logvar = nn.Linear(embedding_dim, embedding_dim)

    def _build_flow(self, embedding_dim: int, n_transforms: int, hidden_dim: int):
        from nflows.flows import Flow
        from nflows.distributions.normal import StandardNormal
        from nflows.transforms.base import CompositeTransform
        from nflows.transforms.autoregressive import MaskedAffineAutoregressiveTransform

        base_dist = StandardNormal([embedding_dim])
        transforms = [
            MaskedAffineAutoregressiveTransform(
                features=embedding_dim,
                hidden_features=hidden_dim,
                context_features=embedding_dim
            )
            for _ in range(n_transforms)
        ]
        return Flow(CompositeTransform(transforms), base_dist)

    def _sample_latent(self, h_cls):
        """Return z, mu, logvar for variational regularization."""
        mu = self.to_mu(h_cls)
        logvar = self.to_logvar(h_cls)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z, mu, logvar

    def kl_loss(self, mu, logvar):
        """KL divergence with standard Normal prior."""
        prior = Normal(torch.zeros_like(mu), torch.ones_like(mu))
        posterior = Normal(mu, torch.exp(0.5 * logvar))
        kl = kl_divergence(posterior, prior).sum(dim=-1).mean()
        return kl

    def forward(self, center, neighbors):
        """
        center: (B, D)
        neighbors: (B, N, D)
        """
        B, N, D = neighbors.size()

        # Sequence: [CLS], center, all but last neighbor
        cls_tokens = self.cls_token.expand(B, -1, -1)
        prefix_neighbors = neighbors[:, :-1, :]
        seq = torch.cat([cls_tokens, center.unsqueeze(1), prefix_neighbors], dim=1)

        # Positional encodings
        seq = seq + self.positional_enc[:, :seq.size(1), :]

        # Encode
        h = self.transformer(seq)
        h_cls = h[:, 0, :]  # (B, D)

        # Variational reparameterization
        z, mu, logvar = self._sample_latent(h_cls)

        # Last neighbor
        next_token = neighbors[:, -1, :]

        # Flow log-prob conditioned on latent z
        log_prob = self.flow.log_prob(next_token, context=z)

        # KL divergence regularization
        kl = self.kl_loss(mu, logvar)

        total_loss = -log_prob.mean() + self.kl_beta * kl

        return {
            "log_prob": log_prob,
            "kl": kl,
            "loss": total_loss,
            "z": z
        }
