"""
Fashion BERT (OutfitTransformer) - BERT-style masked prediction model for outfit generation.

This module implements a Transformer encoder that:
1. Takes a 6-slot outfit with some slots masked
2. Predicts embeddings for masked slots
3. Uses cosine similarity loss between predicted and target embeddings

Compatible with Hugging Face Transformers library:
    from transformers import AutoModel
    model = AutoModel.from_pretrained("mohowu/outfit-recommendation", trust_remote_code=True)
"""

import logging
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from transformers import PreTrainedModel, PretrainedConfig

logger = logging.getLogger(__name__)


# Category-to-slot mapping for fixed 6-slot outfit representation
# Based on smart_wardrobe Category enum values
CATEGORY_TO_SLOT = {
    # Slot 0: Top / Full Body (Primary garment)
    # TOP_CATEGORIES
    "t-shirts": 0,
    "blouses": 0,
    "shirts": 0,
    "knitwear": 0,
    "camisole": 0,
    "tank tops": 0,
    "cardigans/jumpers": 3,
    "vests": 3,
    # FULL_BODY_CATEGORIES
    "dresses": 0,
    "tracksuits": 0,
    # Slot 1: Layering Top (Optional secondary top layer)
    # Reserved for outfits with two tops - no default category mapping
    # Slot 2: Bottom
    # BOTTOM_CATEGORIES
    "trousers": 2,
    "jeans": 2,
    "skirts/shorts": 2,
    # Slot 3: Outerwear
    # OUTERWEAR_CATEGORIES
    "coats/trench coats": 3,
    "jackets": 3,
    "blazers/waistcoats": 3,
    # Slot 4: Shoes
    "shoes": 4,
    "boots": 4,
    "sneakers": 4,
    "heels": 4,
    "sandals": 4,
    "flats": 4,
    "loafers": 4,
    # Slot 5: Bags
    "bags": 5,
    "handbags": 5,
    "backpacks": 5,
    "totes": 5,
    "clutches": 5,
    "purses": 5,
}

# Full-body categories that occupy slot 0 and force slot 2 (bottom) to be empty
FULL_BODY_CATEGORIES = {"dresses", "tracksuits"}

NUM_SLOTS = 6

# Slot fill policies for inference
OPTIONAL_SLOT_NAMES = {
    "layering_top": 1,
    "outerwear": 3,
}
REQUIRED_SLOTS = {0, 4, 5}  # Top, Shoes, Bags
OPTIONAL_SLOTS = {1, 3}  # Layering Top, Outerwear


class OutfitTransformerConfig(PretrainedConfig):
    """
    Configuration class for OutfitTransformer.

    Args:
        embed_dim: Dimension of input embeddings (default: 768 for CLIP ViT-L/14)
        num_heads: Number of attention heads
        num_layers: Number of transformer encoder layers
        dim_feedforward: Dimension of feedforward network
        dropout: Dropout probability
    """

    model_type = "outfit-transformer"

    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 3072,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout


class OutfitTransformer(PreTrainedModel):
    """
    BERT-style Transformer encoder for outfit completion.

    Takes 6-slot outfit representations with some slots masked and predicts
    embeddings for the masked positions.

    Usage:
        # Load from Hugging Face Hub
        from transformers import AutoModel
        model = AutoModel.from_pretrained("mohowu/outfit-recommendation", trust_remote_code=True)

        # Or import directly
        from outfit_transformer import OutfitTransformer
        model = OutfitTransformer.from_pretrained("mohowu/outfit-recommendation")
    """

    config_class = OutfitTransformerConfig

    @classmethod
    def _can_set_experts_implementation(cls) -> bool:
        # Disable MoE experts check - this model doesn't use MoE
        # and the check fails in notebook environments where __file__ is unavailable
        return False

    def __init__(self, config: OutfitTransformerConfig):
        super().__init__(config)
        self.embed_dim = config.embed_dim
        self.num_slots = NUM_SLOTS
        self.num_heads = config.num_heads
        self.num_layers = config.num_layers
        self.dim_feedforward = config.dim_feedforward
        self.dropout = config.dropout

        # Learnable special tokens
        # mask_token: used to indicate positions we want to predict
        self.mask_token = nn.Parameter(torch.randn(1, 1, config.embed_dim))
        # empty_token: used for slots that are intentionally empty (e.g., no layering)
        # Initialize near zero as empty slots should have minimal influence
        self.empty_token = nn.Parameter(torch.randn(1, 1, config.embed_dim) * 0.01)

        # Learnable positional/slot embeddings (one per slot position)
        self.slot_embeddings = nn.Parameter(
            torch.randn(1, NUM_SLOTS, config.embed_dim) * 0.02
        )

        # Transformer encoder backbone
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.embed_dim,
            nhead=config.num_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=config.num_layers
        )

        self.final_norm = nn.LayerNorm(config.embed_dim)

        # Output projection to predict embeddings
        self.output_proj = nn.Linear(config.embed_dim, config.embed_dim)

        # Initialize weights
        self.post_init()

    def _init_weights(self, module):
        """Initialize weights for stable training."""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        x: Tensor,
        empty_mask: Tensor,
        loss_mask: Tensor,
    ) -> Tensor:
        """
        Forward pass for outfit completion.

        Args:
            x: (B, 6, 768) - Input slot embeddings (zeros where empty or masked)
            empty_mask: (B, 6) - Boolean mask, True for slots that are empty
            loss_mask: (B, 6) - Boolean mask, True for slots we want to predict

        Returns:
            predictions: (B, 6, 768) - Predicted embeddings for all positions
        """
        B = x.shape[0]

        # 1. Replace empty slots with learnable empty_token
        # Expand empty_token to batch size: (1, 1, D) -> (B, 6, D)
        empty_expanded = self.empty_token.expand(B, self.num_slots, -1)
        x = torch.where(empty_mask.unsqueeze(-1), empty_expanded, x)

        # 2. Replace masked slots (for prediction) with learnable mask_token
        mask_expanded = self.mask_token.expand(B, self.num_slots, -1)
        x = torch.where(loss_mask.unsqueeze(-1), mask_expanded, x)

        # 3. Add slot positional embeddings
        x = x + self.slot_embeddings

        # 4. Pass through Transformer encoder
        x = self.transformer(x)

        x = self.final_norm(x)

        # 5. Project to output embeddings
        predictions = self.output_proj(x)

        return predictions

    def save_with_code(
        self, save_directory: str, code_path: str | None = None, **kwargs
    ) -> None:
        """
        Save model, config, and source code to a directory.

        This extends save_pretrained to also copy the model definition file,
        which is required for trust_remote_code=True to work.

        Args:
            save_directory: Directory to save to
            code_path: Path to the outfit_transformer.py file. Required when running
                      in a notebook where __file__ is not available.
            **kwargs: Additional arguments passed to save_pretrained
        """
        import json
        from pathlib import Path

        # Save model and config using HF's method
        self.save_pretrained(save_directory, **kwargs)

        save_dir = Path(save_directory)

        # Add auto_map to config.json for trust_remote_code=True support
        config_path = save_dir / "config.json"
        if config_path.exists():
            config = json.loads(config_path.read_text())
            config["auto_map"] = {
                "AutoConfig": "outfit_transformer.OutfitTransformerConfig",
                "AutoModel": "outfit_transformer.OutfitTransformer",
            }
            config_path.write_text(json.dumps(config, indent=2))

        # Copy the source code file
        if code_path is not None:
            # Use provided path (for Colab)
            src = Path(code_path)
            (save_dir / "outfit_transformer.py").write_text(src.read_text())
        else:
            # Try to use __file__ (for local scripts)
            try:
                src = Path(__file__).resolve()
                (save_dir / "outfit_transformer.py").write_text(src.read_text())
            except Exception:
                raise ValueError(
                    "Could not determine source file path. "
                    "Please provide code_path argument pointing to outfit_transformer.py"
                )


# Register for AutoModel
OutfitTransformerConfig.register_for_auto_class()
OutfitTransformer.register_for_auto_class("AutoModel")


class CosineSimilarityLoss(nn.Module):
    """
    Cosine similarity loss for masked embedding prediction.

    Computes 1 - cosine_similarity between predicted and target embeddings,
    only for masked positions.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        predictions: Tensor,
        targets: Tensor,
        loss_mask: Tensor,
    ) -> Tensor:
        """
        Compute cosine similarity loss for masked positions.

        Args:
            predictions: (B, 6, 768) - Predicted embeddings
            targets: (B, 6, 768) - Target embeddings
            loss_mask: (B, 6) - Boolean mask, True for positions to compute loss

        Returns:
            loss: scalar - Mean cosine distance for masked positions
        """
        # L2-normalize predictions and targets
        pred_norm = F.normalize(predictions, p=2, dim=-1)
        target_norm = F.normalize(targets, p=2, dim=-1)

        # Compute cosine similarity per position: (B, 6)
        cos_sim = (pred_norm * target_norm).sum(dim=-1)

        # Cosine distance = 1 - similarity
        cos_dist = 1 - cos_sim

        # Apply loss_mask and compute mean over masked positions
        masked_loss = cos_dist * loss_mask.float()
        num_masked = loss_mask.float().sum()

        # Avoid division by zero
        if num_masked > 0:
            loss = masked_loss.sum() / num_masked
        else:
            loss = masked_loss.sum()  # Will be 0 if no masked positions

        return loss


class InferenceEngine:
    """
    Iterative decoding engine for outfit generation.

    Given a seed item, generates a complete outfit by iteratively:
    1. Predicting embeddings for masked slots
    2. Finding the best matching inventory item for each predicted slot
    3. Locking the slot with highest confidence match
    4. Repeating until all slots are filled
    """

    def __init__(
        self,
        model: OutfitTransformer,
        inventory: dict[str, dict],
        device: torch.device,
    ):
        """
        Initialize the inference engine.

        Args:
            model: Trained OutfitTransformer model
            inventory: Dict mapping item_id -> {"embedding": [...], "category": "..."}
            device: Device to run inference on
        """
        self.model = model
        self.inventory = inventory
        self.device = device

        # Pre-compute inventory tensors organized by slot
        self._build_slot_inventory()

    def _build_slot_inventory(self):
        """Build inventory lookup organized by slot."""
        self.slot_inventory: dict[int, list[tuple[str, Tensor]]] = {
            i: [] for i in range(NUM_SLOTS)
        }

        for item_id, item_data in self.inventory.items():
            category = item_data["category"].lower()
            if category in CATEGORY_TO_SLOT:
                slot = CATEGORY_TO_SLOT[category]
                embedding = torch.tensor(
                    item_data["embedding"], dtype=torch.float32, device=self.device
                )
                self.slot_inventory[slot].append((item_id, embedding))

        # Stack embeddings for efficient batch similarity computation
        self.slot_embeddings: dict[int, Tensor] = {}
        self.slot_item_ids: dict[int, list[str]] = {}

        for slot, items in self.slot_inventory.items():
            if items:
                self.slot_item_ids[slot] = [item_id for item_id, _ in items]
                self.slot_embeddings[slot] = torch.stack(
                    [emb for _, emb in items], dim=0
                )

    def _get_item_slot(self, item_id: str) -> int:
        """Get the slot index for an item based on its category."""
        category = self.inventory[item_id]["category"].lower()
        return CATEGORY_TO_SLOT.get(category, -1)

    def _is_dress(self, item_id: str) -> bool:
        """Check if an item is a dress."""
        category = self.inventory[item_id]["category"].lower()
        return category in FULL_BODY_CATEGORIES

    def _find_best_match(
        self,
        prediction: Tensor,
        slot: int,
        similarity_threshold: float = 0.8,
        exclude_ids: set[str] | None = None,
    ) -> tuple[str | None, float]:
        """
        Find a matching inventory item for a predicted embedding.

        If any items have similarity > threshold, randomly select one of them.
        Otherwise, return the item with highest similarity.

        Args:
            prediction: (768,) - Predicted embedding
            slot: Slot index to search in
            similarity_threshold: Threshold for random selection (default: 0.8)
            exclude_ids: Set of item IDs to exclude from selection

        Returns:
            Tuple of (item_id, cosine_similarity) or (None, -1.0) if no items in slot
        """
        # Slot 1 (layering_top) uses the same categories as slot 0 (top)
        search_slot = 0 if slot == 1 else slot

        if (
            search_slot not in self.slot_embeddings
            or len(self.slot_embeddings[search_slot]) == 0
        ):
            return None, -1.0

        exclude_ids = exclude_ids or set()

        pred_norm = F.normalize(prediction.unsqueeze(0), p=2, dim=-1)
        inv_norm = F.normalize(self.slot_embeddings[search_slot], p=2, dim=-1)
        similarities = (pred_norm @ inv_norm.T).squeeze(0)

        # Create mask for excluded items
        item_ids = self.slot_item_ids[search_slot]
        exclude_mask = torch.tensor(
            [item_id in exclude_ids for item_id in item_ids],
            dtype=torch.bool,
            device=similarities.device,
        )
        # Set excluded items to -inf so they won't be selected
        similarities = similarities.masked_fill(exclude_mask, float("-inf"))

        # Check if any valid items remain
        valid_mask = ~exclude_mask
        if not valid_mask.any():
            return None, -1.0

        # Find items above threshold (excluding excluded items)
        above_threshold_mask = (similarities > similarity_threshold) & valid_mask
        above_threshold_indices = torch.where(above_threshold_mask)[0]

        if len(above_threshold_indices) > 0:
            # Randomly select from items above threshold
            selected_idx = int(random.choice(above_threshold_indices.tolist()))
            selected_sim = float(similarities[selected_idx].item())
            selected_id = item_ids[selected_idx]
            logger.debug(
                f"Slot {slot} - Randomly selected from {len(above_threshold_indices)} items "
                f"above threshold {similarity_threshold}: {selected_id} (sim: {selected_sim:.4f})"
            )
        else:
            # Fall back to highest similarity among valid items
            selected_idx = int(similarities.argmax().item())
            selected_sim = float(similarities[selected_idx].item())
            selected_id = item_ids[selected_idx]
            logger.debug(
                f"Slot {slot} - No items above threshold {similarity_threshold}, "
                f"using best match: {selected_id} (sim: {selected_sim:.4f})"
            )

        # Log top 10 similarity scores
        top_k: int = min(10, int(valid_mask.sum().item()))
        if top_k > 0:
            # Reset excluded items for logging (show actual similarities)
            log_similarities = (pred_norm @ inv_norm.T).squeeze(0)
            log_similarities = log_similarities.masked_fill(exclude_mask, float("-inf"))
            top_sims, top_indices = torch.topk(log_similarities, top_k)
            top_scores = [
                (item_ids[idx], float(sim))
                for idx, sim in zip(top_indices.tolist(), top_sims.tolist())
            ]
            logger.debug(f"Slot {slot} - Top {top_k} similarities: {top_scores}")

        return selected_id, selected_sim

    @torch.no_grad()
    def generate(
        self,
        seed_item_ids: list[str],
        fill_slots: list[str] | None = None,
    ) -> dict[int, str | None]:
        """
        Generate a complete outfit starting from seed items.

        Args:
            seed_item_ids: List of item IDs to seed the outfit with
            fill_slots: Optional list of optional slot names to fill.
                       Valid names: "layering_top", "outerwear"
                       If not specified, optional slots are left empty.

        Returns:
            Dict mapping slot index -> item_id (or None for empty slots)

        Raises:
            KeyError: If a seed item is not found in inventory
            ValueError: If seed items have unknown categories or conflict on same slot
        """
        self.model.eval()

        # Phase 1: Validate and place seeds
        seed_slots: dict[int, str] = {}
        has_dress = False

        for item_id in seed_item_ids:
            if item_id not in self.inventory:
                raise KeyError(f"Item '{item_id}' not found in inventory")
            slot = self._get_item_slot(item_id)
            if slot == -1:
                raise ValueError(f"Unknown category for item '{item_id}'")
            if slot in seed_slots:
                raise ValueError(
                    f"Slot conflict: '{seed_slots[slot]}' and '{item_id}' both map to slot {slot}"
                )
            seed_slots[slot] = item_id
            if self._is_dress(item_id):
                has_dress = True

        # Phase 2: Initialize outfit tensor
        outfit = torch.zeros(1, NUM_SLOTS, self.model.embed_dim, device=self.device)
        for slot, item_id in seed_slots.items():
            outfit[0, slot] = torch.tensor(
                self.inventory[item_id]["embedding"],
                dtype=torch.float32,
                device=self.device,
            )

        # Phase 3: Determine slot categories
        fill_slots = fill_slots or []
        slots_to_fill = {
            OPTIONAL_SLOT_NAMES[name]
            for name in fill_slots
            if name in OPTIONAL_SLOT_NAMES
        }

        filled_slots = set(seed_slots.keys())
        forced_empty: set[int] = set()

        # If dress, bottom slot must be empty
        if has_dress:
            forced_empty.add(2)
            filled_slots.add(2)

        # Optional slots not requested to fill become forced empty
        for slot in OPTIONAL_SLOTS:
            if slot not in slots_to_fill and slot not in filled_slots:
                forced_empty.add(slot)
                filled_slots.add(slot)

        result: dict[int, str | None] = {i: None for i in range(NUM_SLOTS)}
        used_item_ids: set[str] = set()
        for slot, item_id in seed_slots.items():
            result[slot] = item_id
            used_item_ids.add(item_id)

        slots_to_predict = set(range(NUM_SLOTS)) - filled_slots

        # Phase 4: Iterative slot filling
        for _ in range(NUM_SLOTS - 1):
            if not slots_to_predict:
                break

            empty_mask = torch.zeros(1, NUM_SLOTS, dtype=torch.bool, device=self.device)
            loss_mask = torch.zeros(1, NUM_SLOTS, dtype=torch.bool, device=self.device)

            for slot in forced_empty:
                empty_mask[0, slot] = True
            for slot in slots_to_predict:
                loss_mask[0, slot] = True

            predictions = self.model(outfit, empty_mask, loss_mask)

            best_slot, best_item_id, best_sim = -1, None, -1.0
            for slot in slots_to_predict:
                # For slot 1 (layering_top), exclude items already used in slot 0
                exclude_ids = used_item_ids if slot == 1 else None
                item_id, sim = self._find_best_match(
                    predictions[0, slot], slot, exclude_ids=exclude_ids
                )
                if item_id and sim > best_sim:
                    best_slot, best_item_id, best_sim = slot, item_id, sim

            if best_slot >= 0 and best_item_id:
                filled_slots.add(best_slot)
                slots_to_predict.discard(best_slot)
                result[best_slot] = best_item_id
                used_item_ids.add(best_item_id)
                outfit[0, best_slot] = torch.tensor(
                    self.inventory[best_item_id]["embedding"],
                    dtype=torch.float32,
                    device=self.device,
                )
            else:
                break

        return result


# =============================================================================
# Helper functions for loading from HuggingFace Hub
# =============================================================================


def load_model(
    repo_id: str = "mohowu/outfit-recommendation",
    device: torch.device | str | None = None,
) -> OutfitTransformer:
    """
    Load OutfitTransformer model from HuggingFace Hub.

    Args:
        repo_id: HuggingFace model repository ID
        device: Device to load model on. If None, uses CUDA if available.

    Returns:
        OutfitTransformer model in eval mode
    """
    from transformers import AutoModel

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
    model.to(device)  # type: ignore[operator]
    model.eval()
    return model  # type: ignore[return-value]


def load_inference_engine(
    inventory: dict[str, dict],
    repo_id: str = "mohowu/outfit-recommendation",
    device: torch.device | str | None = None,
) -> InferenceEngine:
    """
    Load model and create an InferenceEngine ready for outfit generation.

    Args:
        inventory: Dict mapping item_id -> {"embedding": [...], "category": "..."}
        repo_id: HuggingFace model repository ID
        device: Device to run inference on. If None, uses CUDA if available.

    Returns:
        InferenceEngine ready for generating outfits

    Example:
        engine = load_inference_engine(inventory=my_inventory)
        outfit = engine.generate(seed_item_ids=["item_123"])
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(repo_id=repo_id, device=device)
    return InferenceEngine(model=model, inventory=inventory, device=device)  # type: ignore[return-value]


# =============================================================================
# Bootstrap snippet for other projects (copy this)
# =============================================================================

BOOTSTRAP_SNIPPET = '''
# === Load OutfitTransformer in another project ===
# Copy this snippet - no local outfit_transformer.py needed!

def _load_outfit_module(repo_id: str = "mohowu/outfit-recommendation"):
    """Download and import outfit_transformer module from HuggingFace."""
    import importlib.util
    import sys
    from huggingface_hub import hf_hub_download

    module_path = hf_hub_download(repo_id, "outfit_transformer.py")
    spec = importlib.util.spec_from_file_location("outfit_transformer", module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["outfit_transformer"] = module
    spec.loader.exec_module(module)
    return module

# Load the module
outfit_transformer = _load_outfit_module()

# Now use the helper functions:
engine = outfit_transformer.load_inference_engine(inventory=your_inventory)
outfit = engine.generate(seed_item_ids=["item_123"], fill_slots=["outerwear"])

# Or load just the model:
model = outfit_transformer.load_model()
# === End Bootstrap ===
'''
