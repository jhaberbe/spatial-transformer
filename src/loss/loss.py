import torch
import torch.distributions
import torch.nn.functional as F

def negative_binomial_loss(x, log_mu, log_theta, size_factors):
    """
    x: observed counts (integer tensor)
    log_mu: decoded log mean (float tensor)
    log_theta: scalar or tensor, shared dispersion (log scale)
    size_factors: tensor, log scale size factors (same shape as batch size)
    """
    # Adjust log_mu by adding size factors (log scale)
    # size_factors shape: (batch_size,)
    # log_mu shape: (batch_size, n_genes)
    log_mu_adj = log_mu + size_factors.unsqueeze(-1)  # broadcast size_factors

    theta = torch.exp(log_theta)  # dispersion

    # logits for NB parameterization: logits = log_mu - log(mu + theta)
    logits = log_mu_adj - torch.log(torch.exp(log_mu_adj) + theta)

    nb_dist = torch.distributions.NegativeBinomial(total_count=theta, logits=logits)
    # Negative log likelihood (sum over genes and batch)
    neg_log_likelihood = -nb_dist.log_prob(x).sum()

    return neg_log_likelihood

def hurdle_normal_loss(x, logit_p, mu, log_var):
    p = torch.sigmoid(logit_p)
    is_zero = (x == 0).float()

    bern_loss = -(is_zero * torch.log(1 - p + 1e-8) + (1 - is_zero) * torch.log(p + 1e-8))

    std = torch.exp(0.5 * log_var)
    const = torch.log(torch.tensor(2 * torch.pi, device=x.device, dtype=x.dtype))
    gaussian_nll = 0.5 * ( ((x - mu) / std) ** 2 + 2 * torch.log(std) + const )
    gaussian_nll = gaussian_nll * (1 - is_zero)

    total_loss = (bern_loss + gaussian_nll).sum()
    return total_loss

def kl_divergence(log_mu, log_var):
    """
    Standard VAE KL divergence
    """
    kl = -0.5 * torch.sum(1 + log_var - log_mu.pow(2) - log_var.exp())
    return kl

def discriminator_loss(discriminator_logits, specimen_ids):
    """
    Cross-entropy loss for discriminator predicting specimen_ids.
    """
    return F.cross_entropy(discriminator_logits, specimen_ids, reduction="sum")

import torch
from torch import nn
from nflows.flows import Flow
from nflows.distributions.normal import StandardNormal
from nflows.transforms.base import CompositeTransform
from nflows.transforms.autoregressive import MaskedAffineAutoregressiveTransform


class SpatialTransformerFlow(nn.Module):
    """
    A spatial autoregressive transformer with a conditional normalizing flow
    for modeling neighbor embeddings given a center embedding.

    Args:
        embedding_dim (int): Dimensionality of embeddings.
        n_heads (int): Number of attention heads in the Transformer.
        n_layers (int): Number of Transformer encoder layers.
        n_neighbors (int): Number of neighbor embeddings to model.
        n_transforms (int): Number of flow transforms.
        hidden_dim (int): Hidden size in flow transforms.
    """
    def __init__(
        self,
        embedding_dim: int,
        n_heads: int = 8,
        n_layers: int = 4,
        n_neighbors: int = 30,
        n_transforms: int = 4,
        hidden_dim: int = 64
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.n_neighbors = n_neighbors

        # [CLS] token for global context
        self.cls_token = nn.Parameter(torch.randn(1, 1, embedding_dim))

        # Learnable positional encoding
        self.positional_enc = nn.Parameter(
            torch.randn(1, n_neighbors + 2, embedding_dim)  # +2 for CLS + center
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=n_heads,
            dim_feedforward=embedding_dim * 4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Build conditional flow
        self.flow = self._build_flow(embedding_dim, n_transforms, hidden_dim)

    # ------------------------------------------------------------------ #
    #                            Flow Builder                            #
    # ------------------------------------------------------------------ #
    def _build_flow(self, embedding_dim: int, n_transforms: int, hidden_dim: int):
        """Build a simple Masked Affine Autoregressive Flow with context."""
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

    # ------------------------------------------------------------------ #
    #                        Forward: Autoregressive                     #
    # ------------------------------------------------------------------ #
    def forward(self, center: torch.Tensor, neighbors: torch.Tensor):
        """
        Computes log probability of the *last* neighbor given previous context.
        This is suitable for teacher forcing training.

        Args:
            center: (B, D)
            neighbors: (B, N, D)
        Returns:
            log_prob: (B,) log p(neighbors[:, -1] | center, previous neighbors)
        """
        B, N, D = neighbors.size()

        # [CLS] + center + prefix neighbors
        cls_tokens = self.cls_token.expand(B, -1, -1)             # (B, 1, D)
        prefix_neighbors = neighbors[:, :-1, :]                   # (B, N-1, D)
        seq = torch.cat([cls_tokens, center.unsqueeze(1), prefix_neighbors], dim=1)

        # Add positional encoding
        seq = seq + self.positional_enc[:, :seq.size(1), :]

        # Transformer encoding
        h = self.transformer(seq)
        context = h[:, 0, :]  # (B, D) — CLS token representation

        # Target token = last neighbor
        next_token = neighbors[:, -1, :]  # (B, D)

        # Log probability under flow
        log_prob = self.flow.log_prob(next_token, context=context)
        return log_prob

    # ------------------------------------------------------------------ #
    #              Optional: Full sequence teacher-forcing               #
    # ------------------------------------------------------------------ #
    def compute_stepwise_log_probs(self, center: torch.Tensor, neighbors: torch.Tensor):
        """
        Computes autoregressive log-probabilities for all neighbor tokens step by step.
        (Useful for perplexity evaluation)

        Args:
            center: (B, D)
            neighbors: (B, N, D)
        Returns:
            log_probs: (B, N)
        """
        B, N, D = neighbors.size()
        cls_tokens = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls_tokens, center.unsqueeze(1)], dim=1)
        log_probs = []

        for step in range(N):
            seq_with_pos = seq + self.positional_enc[:, :seq.size(1), :]
            h = self.transformer(seq_with_pos)
            context = h[:, 0, :]  # CLS context

            next_token = neighbors[:, step, :]
            step_log_prob = self.flow.log_prob(next_token, context=context)
            log_probs.append(step_log_prob)

            seq = torch.cat([seq, next_token.unsqueeze(1)], dim=1)

        return torch.stack(log_probs, dim=1)

def perplexity_loss(log_probs: torch.Tensor):
    """
    Compute perplexity given stepwise log probabilities.
    Args:
        log_probs: (B, N) tensor of log probabilities
    Returns:
        scalar perplexity (torch scalar)
    """
    nll = -log_probs.mean()
    return torch.exp(nll)
