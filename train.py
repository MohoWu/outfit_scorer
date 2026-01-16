"""
Training script for OutfitCompatibilityModel.

Usage (Colab/Notebook):
    1. Modify the CONFIG dictionary below
    2. Run the cell or: %run train.py
"""

import json
import logging
from pathlib import Path
from typing import Optional

import torch

# =============================================================================
# CONFIGURATION - Modify these parameters directly
# =============================================================================
CONFIG = {
    "data_path": "data/outfits.json",  # Path to JSON data file
    "output_dir": "checkpoints",  # Output directory for checkpoints
    "epochs": 200,  # Number of training epochs
    "batch_size": 512,  # Batch size (smaller = more varied in-batch negatives)
    "lr": 1e-3,  # Learning rate
    "weight_decay": 0.0,  # Weight decay for AdamW (disabled for memorization test)
    "embed_dim": 768,  # Embedding dimension (Marqo-FashionSiglip)
    "num_heads": 8,  # Transformer attention heads
    "num_layers": 0,  # Transformer encoder layers (0 = bypass mode with mean pooling)
    "dropout": 0.0,  # Dropout rate (disabled for memorization test)
    "val_split": 0.0,  # Validation split ratio (0 = train on full dataset)
    "device": "auto",  # Device: "auto", "cpu", "cuda", "mps"
    "resume": None,  # Path to checkpoint to resume (or None)
    "seed": 42,  # Random seed
}
# =============================================================================
from torch import Tensor
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim.lr_scheduler import CosineAnnealingLR

from outfit_compatibility import OutfitCompatibilityModel, compute_batch_loss


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True
)
logger = logging.getLogger(__name__)


class OutfitDataset(Dataset):
    """
    Dataset for outfit compatibility training.

    Expected data format (JSON):
    [
        {
            "context": [[0.1, 0.2, ...], [0.3, 0.4, ...]],  # list of item embeddings
            "positive": [0.5, 0.6, ...],                     # positive item embedding
            "hard_negative": [0.7, 0.8, ...]                 # hard negative embedding
        },
        ...
    ]
    """

    def __init__(self, data: list[dict], embed_dim: int = 768):
        self.data = data
        self.embed_dim = embed_dim

    @classmethod
    def from_dict(
        cls, data: dict | list, embed_dim: int = 768
    ) -> tuple["OutfitDataset", dict[str, list[int]], dict[str, list[int]]]:
        """Load dataset from a pre-loaded dict or list.

        Args:
            data: Either a list of samples, or a dict with keys:
                - "samples": list of sample dicts
                - "good_matches": dict mapping sample index (str) -> list of matching indices
                - "positives": dict mapping sample index (str) -> list of indices with same positive
            embed_dim: Embedding dimension.

        Returns:
            Tuple of (dataset, good_match_lookup, positives_lookup).
        """
        if isinstance(data, list):
            samples = data
            good_matches: dict[str, list[int]] = {}
            positives: dict[str, list[int]] = {}
        else:
            samples = data.get("sample", [])
            good_matches = data.get("good_matches", {})
            positives = data.get("positives", {})
        return cls(samples, embed_dim), good_matches, positives

    @classmethod
    def from_json(
        cls, path: str, embed_dim: int = 768
    ) -> tuple["OutfitDataset", dict[str, list[int]], dict[str, list[int]]]:
        """Load dataset from JSON file.

        Returns:
            Tuple of (dataset, good_match_lookup, positives_lookup).
            good_match_lookup maps sample index (str) to list of matching indices.
            positives_lookup maps sample index (str) to list of indices sharing
            the same positive item (for collision-aware training).
        """
        with open(path, "r") as f:
            data = json.load(f)
        return cls.from_dict(data, embed_dim)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        item = self.data[idx]

        # Convert list[float] to tensors
        context = torch.tensor(item["context"], dtype=torch.float32)
        positive = torch.tensor(item["positive"], dtype=torch.float32)
        hard_negative = torch.tensor(item["hard_negative"], dtype=torch.float32)

        return {
            "context": context,  # (S, D)
            "positive": positive,  # (D,)
            "hard_negative": hard_negative,  # (D,)
            "item_id": idx,  # Track sample index for dynamic targets
        }


def collate_fn(batch: list[dict]) -> dict:
    """
    Collate function to handle variable-length context sequences.
    Pads context items to the max sequence length in the batch.
    Returns a padding mask for the Transformer attention.
    """
    # Find max context length in this batch
    max_len = max(item["context"].shape[0] for item in batch)
    embed_dim = batch[0]["context"].shape[1]

    contexts = []
    padding_masks = []
    positives = []
    hard_negatives = []
    batch_ids = []

    for item in batch:
        ctx = item["context"]
        seq_len = ctx.shape[0]

        # Create padding mask: True = padding (ignore), False = real item
        mask = torch.zeros(max_len, dtype=torch.bool)
        mask[seq_len:] = True  # Mark padding positions

        # Pad context if needed
        if seq_len < max_len:
            padding = torch.zeros(max_len - seq_len, embed_dim)
            ctx = torch.cat([ctx, padding], dim=0)

        contexts.append(ctx)
        padding_masks.append(mask)
        positives.append(item["positive"])
        hard_negatives.append(item["hard_negative"])
        batch_ids.append(item["item_id"])

    return {
        "context": torch.stack(contexts),  # (B, S, D)
        "padding_mask": torch.stack(padding_masks),  # (B, S) - True = ignore
        "positive": torch.stack(positives),  # (B, D)
        "hard_negative": torch.stack(hard_negatives),  # (B, D)
        "batch_ids": batch_ids,  # list[int] - sample indices for dynamic targets
    }


def build_dynamic_targets(
    batch_ids: list[int],
    good_match_lookup: dict[str, list[int]],
    positives_lookup: dict[str, list[int]],
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Build (N, N) target matrix and positive collision mask.

    Args:
        batch_ids: List of sample indices in current batch.
        good_match_lookup: Maps sample index (str) -> list of matching indices.
        positives_lookup: Maps sample index (str) -> list of indices sharing
            the same positive item.
        device: Target device for the tensor.

    Returns:
        targets: (N, N) matrix with 0.6 for good matches, 1.0 for positive collisions.
        pos_collision_mask: (N, N) boolean mask where True indicates duplicate positives.
    """
    N = len(batch_ids)
    targets = torch.zeros(N, N, device=device)
    pos_collision_mask = torch.zeros(N, N, dtype=torch.bool, device=device)

    # Create reverse lookup: sample_id -> batch index
    id_to_idx = {item_id: i for i, item_id in enumerate(batch_ids)}

    # Set good_matches to 0.6
    for i, anchor_id in enumerate(batch_ids):
        match_ids = good_match_lookup.get(str(anchor_id), [])
        for match_id in match_ids:
            if match_id in id_to_idx:
                j = id_to_idx[match_id]
                targets[i, j] = 0.6

    # Set positive collisions to 1.0 (overwrites 0.6 if overlap)
    for i, anchor_id in enumerate(batch_ids):
        pos_ids = positives_lookup.get(str(anchor_id), [])
        for pos_id in pos_ids:
            if pos_id in id_to_idx:
                j = id_to_idx[pos_id]
                targets[i, j] = 1.0
                pos_collision_mask[i, j] = True

    return targets, pos_collision_mask


def train_epoch(
    model: OutfitCompatibilityModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    good_match_lookup: Optional[dict[str, list[int]]] = None,
    positives_lookup: Optional[dict[str, list[int]]] = None,
) -> float:
    """Train for one epoch. Returns average loss.

    Args:
        model: The OutfitCompatibilityModel to train.
        dataloader: DataLoader providing training batches.
        optimizer: Optimizer for parameter updates.
        device: Device to run training on.
        good_match_lookup: Optional dict mapping sample index (str) -> list of
            matching indices. Used to build dynamic soft targets (0.6) per batch.
        positives_lookup: Optional dict mapping sample index (str) -> list of
            indices sharing the same positive item. Used for collision-aware training.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch in dataloader:
        context = batch["context"].to(device)
        padding_mask = batch["padding_mask"].to(device)
        positive = batch["positive"].to(device)
        hard_negative = batch["hard_negative"].to(device)
        batch_ids = batch["batch_ids"]

        # Build dynamic targets if lookups are provided
        custom_targets = None
        pos_collision_mask = None
        if good_match_lookup or positives_lookup:
            custom_targets, pos_collision_mask = build_dynamic_targets(
                batch_ids,
                good_match_lookup or {},
                positives_lookup or {},
                device,
            )

        # Forward pass with padding mask
        context_vecs = model.encode_context(context, padding_mask)
        loss = compute_batch_loss(
            model,
            context_vecs,
            positive,
            hard_negative,
            custom_targets,
            pos_collision_mask,
        )

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


@torch.no_grad()
def validate(
    model: OutfitCompatibilityModel,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    """Validate the model. Returns average loss."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    for batch in dataloader:
        context = batch["context"].to(device)
        padding_mask = batch["padding_mask"].to(device)
        positive = batch["positive"].to(device)
        hard_negative = batch["hard_negative"].to(device)

        context_vecs = model.encode_context(context, padding_mask)
        loss = compute_batch_loss(model, context_vecs, positive, hard_negative)

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


def save_checkpoint(
    model: OutfitCompatibilityModel,
    optimizer: torch.optim.Optimizer,
    scheduler: CosineAnnealingLR,
    epoch: int,
    loss: float,
    path: str,
) -> None:
    """Save training checkpoint."""
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "loss": loss,
        },
        path,
    )
    logger.info(f"Checkpoint saved: {path}")


def load_checkpoint(
    path: str,
    model: OutfitCompatibilityModel,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[CosineAnnealingLR] = None,
) -> int:
    """Load training checkpoint. Returns the epoch to resume from."""
    checkpoint = torch.load(path, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    logger.info(f"Checkpoint loaded: {path} (epoch {checkpoint['epoch']})")
    return checkpoint["epoch"]


def main(config: Optional[dict] = None, data: Optional[dict] = None):
    """
    Main training function.

    Args:
        config: Optional config dict. If None, uses global CONFIG.
        data: Optional pre-loaded data dict with keys:
            - "samples": list of sample dicts
            - "good_matches": dict mapping sample index (str) -> list of matching indices
            - "positives": dict mapping sample index (str) -> list of indices with same positive
            If None, loads from cfg["data_path"].
    """
    cfg = config or CONFIG

    # Set seed for reproducibility
    torch.manual_seed(cfg["seed"])

    # Device selection
    if cfg["device"] == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():  # type: ignore[attr-defined]
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(cfg["device"])
    logger.info(f"Using device: {device}")

    # Create output directory
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data (with good_match_lookup and positives_lookup for dynamic targets)
    if data is not None:
        logger.info("Using pre-loaded data")
        dataset, good_match_lookup, positives_lookup = OutfitDataset.from_dict(
            data, embed_dim=cfg["embed_dim"]
        )
    else:
        logger.info(f"Loading data from {cfg['data_path']}")
        dataset, good_match_lookup, positives_lookup = OutfitDataset.from_json(
            cfg["data_path"], embed_dim=cfg["embed_dim"]
        )
    logger.info(f"Dataset size: {len(dataset)}")
    if good_match_lookup:
        logger.info(f"Good match pairs loaded: {len(good_match_lookup)} anchors")
    if positives_lookup:
        logger.info(f"Positives lookup loaded: {len(positives_lookup)} anchors")

    # Train/val split (conditional)
    val_loader = None
    if cfg["val_split"] > 0:
        val_size = int(len(dataset) * cfg["val_split"])
        train_size = len(dataset) - val_size
        train_dataset, val_dataset = random_split(
            dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(cfg["seed"]),
        )
        logger.info(f"Train size: {train_size}, Val size: {val_size}")
        val_loader = DataLoader(
            val_dataset,
            batch_size=cfg["batch_size"],
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
    else:
        train_dataset = dataset
        logger.info("Training on full dataset (no validation split)")

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,  # Set to 0 for Colab compatibility
        pin_memory=(device.type == "cuda"),
    )

    # Model
    model = OutfitCompatibilityModel(
        embed_dim=cfg["embed_dim"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {num_params:,}")

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"], eta_min=cfg["lr"] * 0.01
    )

    # Resume from checkpoint if specified
    start_epoch = 0
    if cfg["resume"]:
        start_epoch = load_checkpoint(cfg["resume"], model, optimizer, scheduler)

    # Training loop
    best_loss = float("inf")
    track_loss = float("inf")  # Loss used for tracking (val_loss or train_loss)

    logger.info("Starting training...")
    for epoch in range(start_epoch, cfg["epochs"]):
        # Train (with dynamic soft targets if lookups provided)
        train_loss = train_epoch(
            model, train_loader, optimizer, device, good_match_lookup, positives_lookup
        )

        # Validate (if validation loader exists)
        if val_loader is not None:
            val_loss = validate(model, val_loader, device)
            track_loss = val_loss
            log_msg = (
                f"Epoch {epoch+1}/{cfg['epochs']} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f}"
            )
        else:
            track_loss = train_loss
            log_msg = (
                f"Epoch {epoch+1}/{cfg['epochs']} | " f"Train Loss: {train_loss:.4f}"
            )

        # Update learning rate (disabled - constant LR works better for small datasets)
        # scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(f"{log_msg} | LR: {current_lr:.2e}")

        # Save best model
        if track_loss < best_loss:
            best_loss = track_loss
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                track_loss,
                str(output_dir / "best_model.pt"),
            )

        # Save periodic checkpoint
        if (epoch + 1) % 10 == 0:
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                track_loss,
                str(output_dir / f"checkpoint_epoch_{epoch+1}.pt"),
            )

    # Save final model
    save_checkpoint(
        model,
        optimizer,
        scheduler,
        cfg["epochs"] - 1,
        track_loss,
        str(output_dir / "final_model.pt"),
    )

    logger.info(f"Training complete. Best loss: {best_loss:.4f}")


if __name__ == "__main__":
    main()
