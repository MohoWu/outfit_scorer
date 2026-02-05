"""
Context-Aware Compatibility Re-ranker for Fashion Outfits

This module implements a model that scores how well a candidate item fits
an existing partial outfit using pre-computed embeddings (Marqo-FashionSiglip, dim=768).
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from torch import Tensor

logger = logging.getLogger(__name__)


class OutfitCompatibilityModel(nn.Module):
    """
    Context-Aware Compatibility Re-ranker.

    Combines a Transformer encoder for context aggregation with an MLP scoring head
    for computing compatibility scores between outfit contexts and candidate items.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 8,
        num_layers: int = 3,
        mlp_hidden: int = 1024,
        dropout: float = 0.0,
        max_seq_len: int = 10,
        num_failure_classes: int = 5,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        self.num_layers = num_layers

        # Learnable input scale to amplify small embedding differences
        self.input_scale = nn.Parameter(torch.tensor(20.0))

        # Transformer components (only created if num_layers > 0)
        if num_layers > 0:
            logger.info(f"Transformer mode: {num_layers} layers, {num_heads} heads")
            # Learnable [CLS] token
            self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))

            # Learnable positional encoding (max_seq_len + 1 for CLS token)
            # self.pos_encoding = nn.Parameter(torch.randn(1, max_seq_len + 1, embed_dim))

            # Transformer encoder
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=embed_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                encoder_layer, num_layers=num_layers
            )
        else:
            logger.info("Bypass mode: using Masked Mean Pooling (no Transformer)")

        # Shared backbone for scoring and failure classification
        # Input: concat(product, diff, dot_prod) -> 2 * embed_dim + 1
        self.mlp_backbone = nn.Sequential(
            nn.Linear(2 * embed_dim + 1, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, mlp_hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Score head (compatibility)
        self.score_head = nn.Linear(mlp_hidden // 2, 1)

        # Failure classifier (multi-label)
        self.num_failure_classes = num_failure_classes
        self.failure_classifier = nn.Linear(mlp_hidden // 2, num_failure_classes)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with small values for stable training."""
        if self.num_layers > 0:
            nn.init.normal_(self.cls_token, std=0.02)
            # nn.init.normal_(self.pos_encoding, std=0.02)

    def encode_context(
        self,
        context_items: Tensor,
        padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Encode a batch of outfit contexts into context vectors.

        Args:
            context_items: (B, S, D) - batch of item embeddings forming the context
            padding_mask: (B, S) optional - True for positions to ignore (padding)

        Returns:
            context_vec: (B, D) - aggregated context vector for each outfit
        """
        B, S, _ = context_items.shape

        if self.num_layers > 0:
            # Transformer mode: use CLS token + positional encoding
            # Expand CLS token to batch size: (1, 1, D) -> (B, 1, D)
            cls_tokens = self.cls_token.expand(B, -1, -1)

            # Prepend CLS token: (B, S+1, D)
            x = torch.cat([cls_tokens, context_items], dim=1)

            # Add positional encoding (slice to actual sequence length)
            # x = x + self.pos_encoding[:, : S + 1, :]

            # Prepend False for CLS token in padding mask (CLS is never masked)
            if padding_mask is not None:
                padding_mask = F.pad(padding_mask, (1, 0), value=False)

            # Pass through transformer with attention mask
            x = self.transformer(x, src_key_padding_mask=padding_mask)

            # Extract CLS token embedding as context vector
            context_vec = x[:, 0, :]  # (B, D)
        else:
            # Bypass mode: Masked Mean Pooling (no CLS token or positional encoding)
            # Invert mask: True=Padding -> False, False=Valid -> True
            if padding_mask is not None:
                mask = (~padding_mask).float()  # (B, S) - 1.0 for valid, 0.0 for pad
            else:
                mask = torch.ones(B, S, device=context_items.device)

            # Expand mask for broadcasting: (B, S) -> (B, S, 1)
            mask = mask.unsqueeze(-1)

            # Masked sum of embeddings
            sum_embeddings = torch.sum(context_items * mask, dim=1)  # (B, D)

            # Count of valid items (clamped to avoid division by zero)
            sum_counts = torch.sum(mask, dim=1).clamp(min=1e-9)  # (B, 1)

            # Mean pooling
            context_vec = sum_embeddings / sum_counts  # (B, D)

        return context_vec

    def score(self, context_vec: Tensor, candidate_vec: Tensor) -> Tensor:
        """
        Compute compatibility score between context and candidate.

        Args:
            context_vec: (B, D) or (B, N, D) - context vectors
            candidate_vec: (B, D) or (B, N, D) - candidate item vectors

        Returns:
            scores: (B,) or (B, N) - compatibility scores (logits)
        """
        # Normalize context_vec to ensure valid cosine geometry
        context_vec = F.normalize(context_vec, p=2, dim=-1)
        candidate_vec = F.normalize(candidate_vec, p=2, dim=-1)

        # Scale inputs to amplify small embedding differences
        context_vec = context_vec * self.input_scale
        candidate_vec = candidate_vec * self.input_scale

        # Element-wise product
        product = context_vec * candidate_vec

        # Absolute difference
        diff = torch.abs(context_vec - candidate_vec)

        # Explicit dot product (global similarity summary)
        dot_prod = torch.sum(product, dim=-1, keepdim=True)

        # Concatenate features: product, diff, dot_prod
        combined = torch.cat([product, diff, dot_prod], dim=-1)

        # Pass through backbone and score head
        backbone_features = self.mlp_backbone(combined)
        scores = self.score_head(backbone_features).squeeze(-1)

        return scores

    def forward_train(
        self,
        context_items: Tensor,
        candidates: Tensor,
        context_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """
        Training forward pass with failure prediction.

        Args:
            context_items: (B, S, D) - batch of outfit context embeddings
            candidates: (B, K, D) - batch of candidate item embeddings
            context_mask: (B, S) optional - True for positions to ignore (padding)

        Returns:
            scores: (B, K) compatibility scores
            failure_logits: (B, K, num_failure_classes)
        """
        B, K, D = candidates.shape

        # Step A: Encode context via Transformer
        context_vec = self.encode_context(context_items, context_mask)  # (B, D)

        # Step B: Broadcast context to match candidates
        context_expanded = context_vec.unsqueeze(1).expand(-1, K, -1)  # (B, K, D)

        # Step C: Flatten for feature computation
        ctx_flat = context_expanded.reshape(B * K, D)  # (B*K, D)
        cand_flat = candidates.reshape(B * K, D)  # (B*K, D)

        # L2 normalize and scale
        ctx_norm = F.normalize(ctx_flat, p=2, dim=-1) * self.input_scale
        cand_norm = F.normalize(cand_flat, p=2, dim=-1) * self.input_scale

        # Feature interaction
        product = ctx_norm * cand_norm
        diff = torch.abs(ctx_norm - cand_norm)
        dot_prod = product.sum(dim=-1, keepdim=True)
        features = torch.cat([product, diff, dot_prod], dim=-1)  # (B*K, 2D+1)

        # Step D: Backbone
        hidden = self.mlp_backbone(features)  # (B*K, 512)

        # Step E: Heads
        scores = self.score_head(hidden).squeeze(-1)  # (B*K,)
        failure_logits = self.failure_classifier(hidden)  # (B*K, num_classes)

        # Reshape to batch
        scores = scores.view(B, K)
        failure_logits = failure_logits.view(B, K, -1)

        return scores, failure_logits

    def forward(
        self,
        context_items: Tensor,
        candidate_items: Tensor,
        padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Inference forward - returns scores only.

        Args:
            context_items: (B, S, D) - batch of outfit context embeddings
            candidate_items: (B, D) or (B, K, D) - batch of candidate item embeddings
            padding_mask: (B, S) optional - True for positions to ignore (padding)

        Returns:
            scores: (B,) for single candidate or (B, K) for multiple candidates
        """
        # Encode context
        context_vec = self.encode_context(context_items, padding_mask)  # (B, D)

        # Handle single candidate vs multiple candidates
        if candidate_items.dim() == 2:
            # Single candidate per sample: (B, D)
            return self.score(context_vec, candidate_items)  # (B,)
        else:
            # Multiple candidates: (B, K, D)
            B, K, D = candidate_items.shape
            context_expanded = context_vec.unsqueeze(1).expand(-1, K, -1)

            ctx_flat = context_expanded.reshape(B * K, -1)
            cand_flat = candidate_items.reshape(B * K, -1)

            scores = self.score(ctx_flat, cand_flat)  # (B*K,)
            return scores.view(B, K)


def compute_listwise_loss(
    scores: Tensor,
    labels: Tensor,
    failure_logits: Tensor,
    failure_targets: Tensor,
    failure_loss_weight: float = 5.0,
) -> Tensor:
    """
    Hierarchical ranking loss with failure prediction.

    Label hierarchy: 3 (Positive) > 2 (Good Match) > 1 (Random) > 0 (Hard Negative)
    Label -1 is ignored (padding).

    Args:
        scores: (B, K) - compatibility scores for each candidate
        labels: (B, K) - labels: 3=positive, 2=good_match, 1=random, 0=hard_neg, -1=padding
        failure_logits: (B, K, num_classes) - failure prediction logits
        failure_targets: (B, K, num_classes) - ground truth failure labels
        failure_loss_weight: Weight for failure prediction loss

    Returns:
        loss: scalar tensor - combined ranking and failure prediction loss
    """
    B, K = scores.shape
    device = scores.device

    # Create masks for each label type
    mask_pos = labels == 3  # (B, K)
    mask_good = labels == 2  # (B, K)
    mask_rand = labels == 1  # (B, K)
    mask_hard = labels == 0  # (B, K)

    def safe_min(scores: Tensor, mask: Tensor) -> Tensor:
        """Min over masked positions, returns inf if no valid positions."""
        masked = scores.masked_fill(~mask, float("inf"))
        return masked.min(dim=-1).values  # (B,)

    def safe_max(scores: Tensor, mask: Tensor) -> Tensor:
        """Max over masked positions, returns -inf if no valid positions."""
        masked = scores.masked_fill(~mask, float("-inf"))
        return masked.max(dim=-1).values  # (B,)

    min_pos = safe_min(scores, mask_pos)  # (B,)
    max_good = safe_max(scores, mask_good)  # (B,)
    min_good = safe_min(scores, mask_good)  # (B,)
    max_rand = safe_max(scores, mask_rand)  # (B,)
    min_rand = safe_min(scores, mask_rand)  # (B,)
    max_hard = safe_max(scores, mask_hard)  # (B,)

    # Check which samples have each tier
    has_pos = mask_pos.any(dim=-1)  # (B,)
    has_good = mask_good.any(dim=-1)  # (B,)
    has_rand = mask_rand.any(dim=-1)  # (B,)
    has_hard = mask_hard.any(dim=-1)  # (B,)

    # Constraint A: min(Pos) > max(Good) + 0.1
    # Only apply where both pos and good exist
    margin_a = 0.1
    valid_a = has_pos & has_good
    loss_a = F.relu(max_good - min_pos + margin_a)  # (B,)
    loss_a = (loss_a * valid_a).sum() / valid_a.sum().clamp(min=1)

    # Constraint B: min(Good) > max(Random) + 0.3
    # Fallback: min(Pos) > max(Random) + 0.4 if no good matches
    margin_b = 0.3
    margin_b_fallback = 0.4

    valid_b = has_good & has_rand
    loss_b = F.relu(max_rand - min_good + margin_b)
    loss_b = (loss_b * valid_b).sum() / valid_b.sum().clamp(min=1)

    # Fallback when no good matches
    valid_b_fallback = has_pos & has_rand & ~has_good
    loss_b_fallback = F.relu(max_rand - min_pos + margin_b_fallback)
    loss_b_fallback = (
        loss_b_fallback * valid_b_fallback
    ).sum() / valid_b_fallback.sum().clamp(min=1)

    # Constraint C: min(Random) > max(Hard) + 0.1
    margin_c = 0.1
    valid_c = has_rand & has_hard
    loss_c = F.relu(max_hard - min_rand + margin_c)
    loss_c = (loss_c * valid_c).sum() / valid_c.sum().clamp(min=1)

    # Failure prediction loss (only on hard negatives)
    # Flatten to get valid hard negative positions
    hard_mask_flat = mask_hard.view(-1)  # (B*K,)
    failure_logits_flat = failure_logits.view(-1, failure_logits.shape[-1])  # (B*K, C)
    failure_targets_flat = failure_targets.view(
        -1, failure_targets.shape[-1]
    )  # (B*K, C)

    if hard_mask_flat.any():
        valid_logits = failure_logits_flat[hard_mask_flat]
        valid_targets = failure_targets_flat[hard_mask_flat]
        loss_failure = F.binary_cross_entropy_with_logits(valid_logits, valid_targets)
    else:
        loss_failure = torch.tensor(0.0, device=device)

    # Total loss
    total_loss = (
        loss_a + loss_b + loss_b_fallback + loss_c + failure_loss_weight * loss_failure
    )

    logger.info(
        f"Losses: A={loss_a.item():.4f}, B={loss_b.item():.4f}, "
        f"B_fallback={loss_b_fallback.item():.4f}, C={loss_c.item():.4f}, "
        f"failure={loss_failure.item():.4f}"
    )

    return total_loss
