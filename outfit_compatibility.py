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
            self.pos_encoding = nn.Parameter(torch.randn(1, max_seq_len + 1, embed_dim))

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

        # MLP scoring head
        # Input: concat(product, diff, dot_prod) -> 2 * embed_dim + 1
        self.scoring_head = nn.Sequential(
            nn.Linear(2 * embed_dim + 1, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1),
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with small values for stable training."""
        if self.num_layers > 0:
            nn.init.normal_(self.cls_token, std=0.02)
            nn.init.normal_(self.pos_encoding, std=0.02)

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
            x = x + self.pos_encoding[:, : S + 1, :]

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

        # Pass through MLP and squeeze last dim
        scores = self.scoring_head(combined).squeeze(-1)

        return scores

    def forward(
        self,
        context_items: Tensor,
        candidate_items: Tensor,
        padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Convenience method: encode context and compute score in one call.

        Args:
            context_items: (B, S, D) - batch of outfit context embeddings
            candidate_items: (B, D) - batch of candidate item embeddings
            padding_mask: (B, S) optional - True for positions to ignore (padding)

        Returns:
            scores: (B,) - compatibility scores
        """
        context_vec = self.encode_context(context_items, padding_mask)
        return self.score(context_vec, candidate_items)


def compute_batch_loss(
    model: OutfitCompatibilityModel,
    context_embeddings: Tensor,
    pos_item_embeddings: Tensor,
    hard_neg_embeddings: Tensor,
    custom_targets: Optional[Tensor] = None,
    pos_collision_mask: Optional[Tensor] = None,
) -> Tensor:
    """
    Compute hierarchical margin ranking loss for outfit compatibility.

    Enforces strict ordering: Positive > Good > Negative using margin ranking loss.

    Rank hierarchy:
    - Rank 1: True Positives (diagonal + positive collisions)
    - Rank 2: Good Matches (from custom_targets lookup, sparse)
    - Rank 3: Hard Negatives (from hard_neg_embeddings)

    Args:
        model: The OutfitCompatibilityModel instance
        context_embeddings: (N, D) - context vectors from transformer
        pos_item_embeddings: (N, D) - positive item embeddings
        hard_neg_embeddings: (N, D) - hard negative embeddings for each sample
        custom_targets: (N, N) optional - custom target matrix for in-batch pairs.
                        Values 0 < target < 0.99 indicate "good matches".
        pos_collision_mask: (N, N) optional - boolean mask where True indicates
                            duplicate positive items (same item at indices i and j).

    Returns:
        loss: scalar tensor - hierarchical margin ranking loss
    """
    N, _ = context_embeddings.shape
    device = context_embeddings.device

    # Step 1: Compute all pairwise scores (N x N)
    context_expanded = context_embeddings.unsqueeze(1).expand(-1, N, -1)
    pos_expanded = pos_item_embeddings.unsqueeze(0).expand(N, -1, -1)
    all_scores = model.score(context_expanded, pos_expanded)  # (N, N)

    # Step 2: Extract pos_scores (diagonal) and compute neg_scores
    pos_scores = all_scores.diagonal()  # (N,)

    # Compute neg_scores: score context[i] vs hard_neg[i]
    neg_scores = (
        model.score(
            context_embeddings.unsqueeze(1),  # (N, 1, D)
            hard_neg_embeddings.unsqueeze(1),  # (N, 1, D)
        )
        .squeeze(-1)
        .squeeze(-1)
    )  # (N,)

    # Step 3: Loss 1 - Baseline (Positive > Negative, margin=0.3)
    target_ones = torch.ones(N, device=device)
    loss_base = F.margin_ranking_loss(
        pos_scores, neg_scores, target=target_ones, margin=0.3
    )

    # Step 4: Build masks for different ranking tiers
    # Positive mask: diagonal + collisions (Rank 1)
    pos_mask = torch.eye(N, dtype=torch.bool, device=device)
    if pos_collision_mask is not None:
        pos_mask = pos_mask | pos_collision_mask

    # Good match mask (Rank 2)
    if custom_targets is not None:
        ct = custom_targets[:N, :N].to(device)
        good_match_mask = (ct > 0.0) & (ct < 0.99)
    else:
        good_match_mask = torch.zeros(N, N, dtype=torch.bool, device=device)
    # Exclude positive collisions from good match mask
    good_match_mask = good_match_mask & ~pos_mask

    # Random negative mask: off-diagonal, not positive, not good match (Rank 3)
    random_neg_mask = ~pos_mask & ~good_match_mask

    num_good_matches = good_match_mask.sum().item()
    num_random_negs = random_neg_mask.sum().item()
    logger.info(
        f"Hierarchical loss: N={N}, good_matches={num_good_matches}, "
        f"random_negs={num_random_negs}, "
        f"pos_collisions={pos_collision_mask.sum().item() if pos_collision_mask is not None else 0}"
    )

    # Step 5: Compute random negative scores per row (hardest in-batch negative)
    # Mask out non-random-neg positions with -inf, then take max per row
    random_neg_scores_matrix = all_scores.clone()
    random_neg_scores_matrix[~random_neg_mask] = float("-inf")
    random_neg_scores_per_row, _ = random_neg_scores_matrix.max(dim=1)  # (N,)

    # Step 6: Compute hierarchical losses
    # Loss 1: Positive > Hard Negative (strongest separation, margin=0.3)
    # Already computed as loss_base

    # Loss 2: Random Negative > Hard Negative (margin=0.1)
    target_ones = torch.ones(N, device=device)
    loss_random_vs_hard = F.margin_ranking_loss(
        random_neg_scores_per_row, neg_scores, target=target_ones, margin=0.1
    )

    # Initialize total loss
    total_loss = loss_base + loss_random_vs_hard
    loss_pos_vs_good_val = "N/A"
    loss_good_vs_random_val = "N/A"

    # Step 7: Compute good match losses (if any good matches exist)
    if num_good_matches > 0:
        rows, _ = good_match_mask.nonzero(as_tuple=True)
        good_scores = all_scores[good_match_mask]  # (num_good_matches,)
        associated_pos_scores = pos_scores[rows]  # (num_good_matches,)
        associated_random_neg_scores = random_neg_scores_per_row[rows]  # (num_good_matches,)

        target_ones_good = torch.ones(good_scores.shape[0], device=device)

        # Loss 3: Positive > Good (fine-grained separation, margin=0.1)
        loss_pos_vs_good = F.margin_ranking_loss(
            associated_pos_scores, good_scores, target=target_ones_good, margin=0.1
        )

        # Loss 4: Good > Random Negative (margin=0.15)
        loss_good_vs_random = F.margin_ranking_loss(
            good_scores, associated_random_neg_scores, target=target_ones_good, margin=0.15
        )

        total_loss = total_loss + loss_pos_vs_good + loss_good_vs_random
        loss_pos_vs_good_val = f"{loss_pos_vs_good.item():.4f}"
        loss_good_vs_random_val = f"{loss_good_vs_random.item():.4f}"

    logger.info(
        f"Losses: base={loss_base.item():.4f}, pos_vs_good={loss_pos_vs_good_val}, "
        f"good_vs_random={loss_good_vs_random_val}, random_vs_hard={loss_random_vs_hard.item():.4f}"
    )

    return total_loss


# if __name__ == "__main__":
#     print("=" * 60)
#     print("Soft-Target BCE Verification")
#     print("=" * 60)

#     # Create dummy model with smaller dimensions for testing
#     model = OutfitCompatibilityModel(embed_dim=64, num_heads=4, num_layers=1)
#     model.eval()
#     print(f"\nModel created with embed_dim=64")

#     # Create dummy batch (N=4)
#     N, D = 4, 64
#     torch.manual_seed(42)
#     context_emb = torch.randn(N, D)
#     pos_emb = torch.randn(N, D)
#     hard_neg_emb = torch.randn(N, D)

#     print(f"\nBatch size: N={N}")
#     print(f"Embedding dim: D={D}")

#     # =========================================================================
#     # Test 1: Default targets (no custom_targets)
#     # =========================================================================
#     print("\n" + "-" * 60)
#     print("Test 1: Default targets (custom_targets=None)")
#     print("-" * 60)

#     loss_default = compute_batch_loss(model, context_emb, pos_emb, hard_neg_emb, None)
#     print(f"Loss (default targets): {loss_default.item():.4f}")

#     # =========================================================================
#     # Test 2: Custom targets with soft label
#     # =========================================================================
#     print("\n" + "-" * 60)
#     print("Test 2: Custom targets with soft label at (0, 2) = 0.6")
#     print("-" * 60)

#     # Custom targets: diagonal=1.0 (will be set by function), but (0,2)=0.6
#     custom_targets = torch.zeros(N, N)
#     custom_targets[0, 2] = 0.6  # Outfit 0 is a partial match for Item 2

#     loss_custom = compute_batch_loss(model, context_emb, pos_emb, hard_neg_emb, custom_targets)
#     print(f"Loss (custom targets): {loss_custom.item():.4f}")

#     # =========================================================================
#     # Verification: Reconstruct targets inside function to verify structure
#     # =========================================================================
#     print("\n" + "-" * 60)
#     print("Target Matrix Verification")
#     print("-" * 60)

#     # Reconstruct what the function does internally
#     targets_in_batch = custom_targets.clone()
#     targets_in_batch.fill_diagonal_(1.0)  # Diagonal always 1.0
#     hard_neg_targets = torch.zeros(N, 1)
#     targets_reconstructed = torch.cat([targets_in_batch, hard_neg_targets], dim=1)

#     print(f"\nTarget matrix shape: {tuple(targets_reconstructed.shape)} (expected: ({N}, {N+1}))")
#     print(f"\nFirst 4 columns (in-batch targets):")
#     print(targets_reconstructed[:, :N])
#     print(f"\nLast column (hard neg targets):")
#     print(targets_reconstructed[:, -1])

#     # Specific verifications
#     print("\n" + "-" * 60)
#     print("Specific Value Checks")
#     print("-" * 60)

#     checks = [
#         ("targets[0, 0] (diagonal)", targets_reconstructed[0, 0].item(), 1.0),
#         ("targets[1, 1] (diagonal)", targets_reconstructed[1, 1].item(), 1.0),
#         ("targets[2, 2] (diagonal)", targets_reconstructed[2, 2].item(), 1.0),
#         ("targets[3, 3] (diagonal)", targets_reconstructed[3, 3].item(), 1.0),
#         ("targets[0, 2] (custom soft)", targets_reconstructed[0, 2].item(), 0.6),
#         ("targets[0, 1] (off-diag default)", targets_reconstructed[0, 1].item(), 0.0),
#         ("targets[0, 4] (hard neg)", targets_reconstructed[0, 4].item(), 0.0),
#         ("targets[1, 4] (hard neg)", targets_reconstructed[1, 4].item(), 0.0),
#         ("targets[2, 4] (hard neg)", targets_reconstructed[2, 4].item(), 0.0),
#         ("targets[3, 4] (hard neg)", targets_reconstructed[3, 4].item(), 0.0),
#     ]

#     all_passed = True
#     for name, actual, expected in checks:
#         status = "PASS" if abs(actual - expected) < 1e-6 else "FAIL"
#         if status == "FAIL":
#             all_passed = False
#         print(f"  {name}: {actual} (expected {expected}) [{status}]")

#     # =========================================================================
#     # Test 3: predict_proba method
#     # =========================================================================
#     print("\n" + "-" * 60)
#     print("Test 3: predict_proba method")
#     print("-" * 60)

#     # Create context items (needs sequence dimension)
#     context_items = torch.randn(N, 3, D)  # N samples, 3 items each
#     candidate_items = torch.randn(N, D)

#     probs = model.predict_proba(context_items, candidate_items)
#     print(f"Probabilities shape: {tuple(probs.shape)} (expected: ({N},))")
#     print(f"Probabilities range: [{probs.min().item():.4f}, {probs.max().item():.4f}] (expected: [0, 1])")

#     # Verify probabilities are in valid range
#     probs_valid = (probs >= 0).all() and (probs <= 1).all()
#     print(f"All probabilities in [0, 1]: {probs_valid}")

#     # =========================================================================
#     # Test 4: Gradient flow
#     # =========================================================================
#     print("\n" + "-" * 60)
#     print("Test 4: Gradient flow")
#     print("-" * 60)

#     model.train()
#     context_emb_grad = torch.randn(N, D, requires_grad=True)
#     # Need to create fresh embeddings for gradient test
#     context_items_grad = torch.randn(N, 3, D)
#     context_vecs = model.encode_context(context_items_grad)
#     loss_grad = compute_batch_loss(model, context_vecs, pos_emb, hard_neg_emb, custom_targets)
#     loss_grad.backward()
#     print("Gradient flow: OK (backward pass succeeded)")

#     # =========================================================================
#     # Test 5: Loss weight verification
#     # =========================================================================
#     print("\n" + "-" * 60)
#     print("Test 5: Loss weight verification")
#     print("-" * 60)

#     # Reconstruct loss weights as computed in compute_batch_loss
#     pos_scale = N
#     loss_weights = torch.ones(N, N + 1)
#     diag_indices = torch.arange(N)
#     loss_weights[diag_indices, diag_indices] = pos_scale
#     # Good match at (0, 2) with value 0.6
#     good_match_mask = (custom_targets > 0) & (custom_targets < 1)
#     loss_weights[:, :N][good_match_mask] = pos_scale * 0.8

#     print(f"\nLoss weight matrix (N={N}, pos_scale={pos_scale}):")
#     print(loss_weights)

#     weight_checks = [
#         ("weight[0, 0] (diagonal/perfect)", loss_weights[0, 0].item(), float(pos_scale)),
#         ("weight[1, 1] (diagonal/perfect)", loss_weights[1, 1].item(), float(pos_scale)),
#         ("weight[0, 2] (good match)", loss_weights[0, 2].item(), pos_scale * 0.8),
#         ("weight[0, 1] (negative)", loss_weights[0, 1].item(), 1.0),
#         ("weight[0, 4] (hard neg)", loss_weights[0, 4].item(), 1.0),
#     ]

#     for name, actual, expected in weight_checks:
#         status = "PASS" if abs(actual - expected) < 1e-6 else "FAIL"
#         if status == "FAIL":
#             all_passed = False
#         print(f"  {name}: {actual} (expected {expected}) [{status}]")

#     # =========================================================================
#     # Summary
#     # =========================================================================
#     print("\n" + "=" * 60)
#     if all_passed:
#         print("All verifications PASSED!")
#     else:
#         print("Some verifications FAILED!")
#     print("=" * 60)
