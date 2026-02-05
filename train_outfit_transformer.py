"""
Training script for OutfitTransformer (Fashion BERT).

This script implements:
1. OutfitDataset - Maps outfit item IDs to fixed 6-slot tensor representation
2. DynamicMaskCollator - Randomly masks 1-5 slots per outfit for training
3. Training loop with AMP (mixed precision) optimized for T4 GPU

Data Schema:
    outfits.json: [
        ["item_id_A", "item_id_B", ...],  # Variable length outfit
        ...
    ]

    inventory.json: {
        "item_id": {
            "embedding": [float, ...],  # 768-dim
            "category": "string"
        }
    }
"""

import json
import logging
import random
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torch.utils.data import Dataset, DataLoader, random_split

import torch.nn.functional as F

import wandb  # type: ignore[import]

from outfit_transformer import (
    OutfitTransformer,
    OutfitTransformerConfig,
    CosineSimilarityLoss,
    CATEGORY_TO_SLOT,
    FULL_BODY_CATEGORIES,
    NUM_SLOTS,
)

# =============================================================================
# CONFIGURATION - Optimized for T4 GPU
# =============================================================================
CONFIG = {
    # Data paths
    "inventory_path": "data/inventory.json",
    "outfits_path": "data/outfits.json",
    "output_dir": "checkpoints",
    # Model architecture
    "embed_dim": 768,
    "num_heads": 8,
    "num_layers": 4,
    "dim_feedforward": 3072,
    "dropout": 0.1,
    # Training parameters
    "batch_size": 64,  # Safe for T4, can increase to 128
    "lr": 1e-4,
    "weight_decay": 0.01,
    "epochs": 100,
    "warmup_epochs": 5,  # Linear warmup for first N epochs
    "min_lr": 1e-6,  # Minimum LR at end of cosine annealing
    "min_masks": 1,
    "max_masks": 5,
    # T4 Optimizations
    "use_amp": True,  # Mixed precision for ~2x speedup
    "gradient_accumulation": 1,
    "save_every_n_epochs": 10,  # Checkpoint frequently for Colab
    # Weights & Biases
    "use_wandb": True,
    "wandb_project": "outfit-transformer",
    "wandb_run_name": None,  # Auto-generated if None
    # General
    "device": "auto",
    "resume": None,
    "seed": 42,
}

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True
)
logger = logging.getLogger(__name__)


class OutfitSlotDataset(Dataset):
    """
    Dataset that converts outfit item lists to fixed 6-slot tensor representation.

    Each outfit is mapped to:
    - slots: (6, 768) tensor with item embeddings (zeros for empty slots)
    - empty_mask: (6,) boolean tensor, True for slots that are empty
    """

    def __init__(
        self,
        outfits: list[list[str]],
        inventory: dict[str, dict],
        embed_dim: int = 768,
    ):
        """
        Initialize the dataset.

        Args:
            outfits: List of outfits, each outfit is a list of item IDs
            inventory: Dict mapping item_id -> {"embedding": [...], "category": "..."}
            embed_dim: Embedding dimension (768 for SigLIP)
        """
        self.outfits = outfits
        self.inventory = inventory
        self.embed_dim = embed_dim

        # Pre-convert embeddings to tensors for efficiency
        self.embeddings: dict[str, Tensor] = {}
        for item_id, item_data in inventory.items():
            self.embeddings[item_id] = torch.tensor(
                item_data["embedding"], dtype=torch.float32
            )

        # Validate and filter outfits
        self._validate_outfits()

    def _validate_outfits(self):
        """Validate outfits and log statistics."""
        valid_outfits = []
        skipped = 0

        for outfit in self.outfits:
            # Check all items exist in inventory
            if not all(item_id in self.inventory for item_id in outfit):
                skipped += 1
                continue

            # Check at least one item maps to a known slot
            has_valid_item = False
            for item_id in outfit:
                category = self.inventory[item_id]["category"].lower()
                if category in CATEGORY_TO_SLOT:
                    has_valid_item = True
                    break

            if has_valid_item:
                valid_outfits.append(outfit)
            else:
                skipped += 1

        self.outfits = valid_outfits
        logger.info(f"Valid outfits: {len(valid_outfits)}, Skipped: {skipped}")

    def _get_item_slot(self, item_id: str) -> int:
        """Get the slot index for an item based on its category."""
        category = self.inventory[item_id]["category"].lower()
        return CATEGORY_TO_SLOT.get(category, -1)

    def _is_dress(self, item_id: str) -> bool:
        """Check if an item is a dress."""
        category = self.inventory[item_id]["category"].lower()
        return category in FULL_BODY_CATEGORIES

    def __len__(self) -> int:
        return len(self.outfits)

    def __getitem__(self, idx: int) -> dict:
        """
        Get a single outfit as 6-slot tensor representation.

        Returns:
            dict with:
            - slots: (6, 768) tensor with embeddings (zeros for empty)
            - empty_mask: (6,) boolean tensor, True for empty slots
        """
        outfit = self.outfits[idx]

        # Initialize slots tensor and empty mask
        slots = torch.zeros(NUM_SLOTS, self.embed_dim)
        empty_mask = torch.ones(NUM_SLOTS, dtype=torch.bool)  # Start all as empty
        has_full_body = False

        # Map items to slots
        for item_id in outfit:
            slot = self._get_item_slot(item_id)
            if slot < 0:
                category = self.inventory[item_id]["category"]
                logger.warning(f"Item {item_id} has unknown category '{category}', skipping")
                continue

            # Handle two tops: if slot 0 is already filled, use slot 1 (layering)
            if slot == 0 and not empty_mask[0]:
                slot = 1

            # Fill the slot
            slots[slot] = self.embeddings[item_id]
            empty_mask[slot] = False

            # Track if outfit has a full-body item (dress/tracksuit)
            if self._is_dress(item_id):
                has_full_body = True

        # Enforce full-body constraint: if slot 0 is full-body, slot 2 must be empty
        if has_full_body:
            slots[2] = torch.zeros(self.embed_dim)
            empty_mask[2] = True

        return {
            "slots": slots,  # (6, 768)
            "empty_mask": empty_mask,  # (6,)
        }


class DynamicMaskCollator:
    """Collator that randomly masks 1-N slots with actual items for training."""

    def __init__(self, min_masks: int = 1, max_masks: int = 5):
        self.min_masks = min_masks
        self.max_masks = max_masks

    def __call__(self, batch: list[dict]) -> dict:
        B = len(batch)
        embed_dim = batch[0]["slots"].shape[-1]

        targets = torch.stack([b["slots"] for b in batch])  # (B, 6, 768)
        empty_mask = torch.stack([b["empty_mask"] for b in batch])  # (B, 6)

        inputs = targets.clone()
        loss_mask = torch.zeros(B, NUM_SLOTS, dtype=torch.bool)

        for i in range(B):
            # Only mask slots that have actual items (not empty slots)
            non_empty_slots = (~empty_mask[i]).nonzero(as_tuple=True)[0].tolist()
            if not non_empty_slots:
                continue

            num_to_mask = random.randint(
                self.min_masks, min(self.max_masks, len(non_empty_slots))
            )
            slots_to_mask = random.sample(non_empty_slots, num_to_mask)

            for slot in slots_to_mask:
                inputs[i, slot] = torch.zeros(embed_dim)
                loss_mask[i, slot] = True

        return {
            "inputs": inputs,
            "targets": targets,
            "empty_mask": empty_mask,
            "loss_mask": loss_mask,
        }


def train_epoch(
    model: OutfitTransformer,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: CosineSimilarityLoss,
    device: torch.device,
    scaler: Optional[GradScaler] = None,
    use_amp: bool = True,
    gradient_accumulation: int = 1,
) -> float:
    """
    Train for one epoch with optional AMP.

    Args:
        model: The OutfitTransformer model
        dataloader: Training data loader
        optimizer: Optimizer
        loss_fn: CosineSimilarityLoss instance
        device: Device to train on
        scaler: GradScaler for AMP (None if not using AMP)
        use_amp: Whether to use automatic mixed precision
        gradient_accumulation: Number of batches to accumulate gradients

    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    optimizer.zero_grad()

    for batch_idx, batch in enumerate(dataloader):
        inputs = batch["inputs"].to(device)
        targets = batch["targets"].to(device)
        empty_mask = batch["empty_mask"].to(device)
        loss_mask = batch["loss_mask"].to(device)

        # Forward pass with AMP
        if use_amp and scaler is not None:
            with autocast():
                predictions = model(inputs, empty_mask, loss_mask)
                loss = loss_fn(predictions, targets, loss_mask)
                loss = loss / gradient_accumulation

            scaler.scale(loss).backward()  # type: ignore[union-attr]

            if (batch_idx + 1) % gradient_accumulation == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        else:
            predictions = model(inputs, empty_mask, loss_mask)
            loss = loss_fn(predictions, targets, loss_mask)
            loss = loss / gradient_accumulation

            loss.backward()

            if (batch_idx + 1) % gradient_accumulation == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

        total_loss += loss.item() * gradient_accumulation
        num_batches += 1

    return total_loss / num_batches


def validate_epoch(
    model: OutfitTransformer,
    dataloader: DataLoader,
    loss_fn: CosineSimilarityLoss,
    device: torch.device,
    inventory_tensor: Tensor,
) -> tuple[float, float]:
    """
    Validate for one epoch and compute metrics.

    Args:
        model: The OutfitTransformer model
        dataloader: Validation data loader
        loss_fn: CosineSimilarityLoss instance
        device: Device to validate on
        inventory_tensor: (N, 768) tensor of all inventory embeddings

    Returns:
        Tuple of (val_loss, recall_at_5)
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    total_masked_slots = 0
    correct_at_5 = 0

    # Normalize inventory embeddings once for efficient similarity computation
    inventory_norm = F.normalize(inventory_tensor, p=2, dim=-1)  # (N, 768)

    with torch.no_grad():
        for batch in dataloader:
            inputs = batch["inputs"].to(device)
            targets = batch["targets"].to(device)
            empty_mask = batch["empty_mask"].to(device)
            loss_mask = batch["loss_mask"].to(device)

            # Forward pass
            predictions = model(inputs, empty_mask, loss_mask)
            loss = loss_fn(predictions, targets, loss_mask)

            total_loss += loss.item()
            num_batches += 1

            # Compute Recall@5 for masked slots
            B = predictions.shape[0]
            for b in range(B):
                for slot in range(NUM_SLOTS):
                    if not loss_mask[b, slot]:
                        continue

                    total_masked_slots += 1
                    pred_vec = predictions[b, slot]  # (768,)
                    target_vec = targets[b, slot]  # (768,)

                    # Normalize prediction
                    pred_norm = F.normalize(
                        pred_vec.unsqueeze(0), p=2, dim=-1
                    )  # (1, 768)

                    # Compute similarities to all inventory items
                    similarities = (pred_norm @ inventory_norm.T).squeeze(0)  # (N,)

                    # Get top-5 indices
                    _, top5_indices = similarities.topk(5)

                    # Compute similarity of target to inventory to find ground truth
                    target_norm = F.normalize(target_vec.unsqueeze(0), p=2, dim=-1)
                    target_similarities = (target_norm @ inventory_norm.T).squeeze(0)
                    gt_idx = int(target_similarities.argmax().item())

                    # Check if ground truth is in top-5
                    if gt_idx in top5_indices.tolist():
                        correct_at_5 += 1

    val_loss = total_loss / num_batches if num_batches > 0 else 0.0
    recall_at_5 = correct_at_5 / total_masked_slots if total_masked_slots > 0 else 0.0

    return val_loss, recall_at_5


def save_checkpoint(
    model: OutfitTransformer,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    path: str,
    scaler: Optional[GradScaler] = None,
    scheduler: Optional[SequentialLR] = None,
) -> None:
    """Save training checkpoint."""
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }
    if scaler is not None:
        checkpoint["scaler_state_dict"] = scaler.state_dict()
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()

    torch.save(checkpoint, path)
    logger.info(f"Checkpoint saved: {path}")


def load_checkpoint(
    path: str,
    model: OutfitTransformer,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[GradScaler] = None,
    scheduler: Optional[SequentialLR] = None,
) -> int:
    """Load training checkpoint. Returns the epoch to resume from."""
    checkpoint = torch.load(path, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    logger.info(f"Checkpoint loaded: {path} (epoch {checkpoint['epoch']})")
    return checkpoint["epoch"]


def main(
    config: Optional[dict] = None,
    outfits: Optional[list[list[str]]] = None,
    inventory: Optional[dict[str, dict]] = None,
):
    """
    Main training function.

    Args:
        config: Optional config dict. If None, uses global CONFIG.
        outfits: Optional pre-loaded outfits list. If None, loads from config path.
        inventory: Optional pre-loaded inventory dict. If None, loads from config path.
    """
    cfg = config or CONFIG

    # Set seeds for reproducibility
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])

    # Device selection
    if cfg["device"] == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch, "backends") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():  # type: ignore[attr-defined]
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(cfg["device"])
    logger.info(f"Using device: {device}")

    # Create output directory
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    if inventory is None:
        logger.info(f"Loading inventory from {cfg['inventory_path']}")
        with open(cfg["inventory_path"], "r") as f:
            inventory = json.load(f)
    assert inventory is not None  # Type narrowing for Pylance
    logger.info(f"Inventory size: {len(inventory)} items")

    if outfits is None:
        logger.info(f"Loading outfits from {cfg['outfits_path']}")
        with open(cfg["outfits_path"], "r") as f:
            outfits = json.load(f)
    assert outfits is not None  # Type narrowing for Pylance
    logger.info(f"Raw outfits count: {len(outfits)}")

    # Create dataset
    full_dataset = OutfitSlotDataset(
        outfits=outfits,
        inventory=inventory,
        embed_dim=cfg["embed_dim"],
    )
    logger.info(f"Full dataset size: {len(full_dataset)} valid outfits")

    # 90/10 train/val split
    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )
    logger.info(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")

    collator = DynamicMaskCollator(
        min_masks=cfg["min_masks"],
        max_masks=cfg["max_masks"],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        collate_fn=collator,
        num_workers=0,  # Set to 0 for Colab compatibility
        pin_memory=(device.type == "cuda"),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["batch_size"],
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # Build inventory tensor for validation Recall@K computation
    inventory_embeddings: list[Tensor] = []
    for item_data in inventory.values():
        inventory_embeddings.append(
            torch.tensor(item_data["embedding"], dtype=torch.float32)
        )
    inventory_tensor = torch.stack(inventory_embeddings, dim=0).to(device)  # (N, 768)
    logger.info(f"Inventory tensor shape: {inventory_tensor.shape}")

    # Initialize model
    model_config = OutfitTransformerConfig(
        embed_dim=cfg["embed_dim"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        dim_feedforward=cfg["dim_feedforward"],
        dropout=cfg["dropout"],
    )
    model = OutfitTransformer(model_config)
    model.to(device)  # type: ignore[operator]

    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {num_params:,}")

    # Loss function
    loss_fn = CosineSimilarityLoss()

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )

    # Learning rate scheduler: linear warmup + cosine annealing
    warmup_epochs = cfg["warmup_epochs"]
    total_epochs = cfg["epochs"]

    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=1e-3,  # Start at lr * 1e-3
        end_factor=1.0,  # Ramp up to full lr
        total_iters=warmup_epochs,
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_epochs - warmup_epochs,
        eta_min=cfg["min_lr"],
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )
    logger.info(
        f"LR schedule: warmup {warmup_epochs} epochs -> "
        f"cosine annealing to {cfg['min_lr']:.0e}"
    )

    # AMP scaler (for T4 GPU)
    scaler: Optional[GradScaler] = None
    use_amp = cfg["use_amp"] and device.type == "cuda"
    if use_amp:
        scaler = GradScaler()
        logger.info("Using Automatic Mixed Precision (AMP)")

    # Initialize Weights & Biases
    use_wandb = cfg.get("use_wandb", False)
    if use_wandb:
        wandb.init(
            project=cfg.get("wandb_project", "outfit-transformer"),
            name=cfg.get("wandb_run_name"),
            config={
                "embed_dim": cfg["embed_dim"],
                "num_heads": cfg["num_heads"],
                "num_layers": cfg["num_layers"],
                "dim_feedforward": cfg["dim_feedforward"],
                "dropout": cfg["dropout"],
                "batch_size": cfg["batch_size"],
                "lr": cfg["lr"],
                "weight_decay": cfg["weight_decay"],
                "epochs": cfg["epochs"],
                "warmup_epochs": cfg["warmup_epochs"],
                "min_lr": cfg["min_lr"],
                "min_masks": cfg["min_masks"],
                "max_masks": cfg["max_masks"],
                "use_amp": use_amp,
                "gradient_accumulation": cfg["gradient_accumulation"],
                "seed": cfg["seed"],
                "num_params": num_params,
                "train_size": len(train_dataset),
                "val_size": len(val_dataset),
                "inventory_size": len(inventory),
            },
        )
        logger.info(f"Weights & Biases initialized: {wandb.run.name}")

    # Resume from checkpoint if specified
    start_epoch = 0
    if cfg["resume"]:
        start_epoch = load_checkpoint(
            cfg["resume"], model, optimizer, scaler, scheduler
        )
        start_epoch += 1  # Resume from next epoch

    # Training loop
    best_val_loss = float("inf")
    train_loss = 0.0  # Initialize for case of 0 epochs
    val_loss = 0.0
    recall_at_5 = 0.0

    logger.info("Starting training...")
    try:
        for epoch in range(start_epoch, cfg["epochs"]):
            train_loss = train_epoch(
                model=model,
                dataloader=train_loader,
                optimizer=optimizer,
                loss_fn=loss_fn,
                device=device,
                scaler=scaler,
                use_amp=use_amp,
                gradient_accumulation=cfg["gradient_accumulation"],
            )

            # Validation
            val_loss, recall_at_5 = validate_epoch(
                model=model,
                dataloader=val_loader,
                loss_fn=loss_fn,
                device=device,
                inventory_tensor=inventory_tensor,
            )

            current_lr = optimizer.param_groups[0]["lr"]
            logger.info(
                f"Epoch {epoch + 1}/{cfg['epochs']} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Recall@5: {recall_at_5:.4f} | "
                f"LR: {current_lr:.2e}"
            )

            # Log to Weights & Biases
            if use_wandb:
                wandb.log(
                    {
                        "epoch": epoch + 1,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "val_recall_at_5": recall_at_5,
                        "learning_rate": current_lr,
                    }
                )

            # Step the learning rate scheduler
            scheduler.step()

            # Save best model based on validation loss
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    model,
                    optimizer,
                    epoch,
                    val_loss,
                    str(output_dir / "best_model.pt"),
                    scaler,
                    scheduler,
                )
                logger.info(f"New best model saved with Val Loss: {val_loss:.4f}")

                # Log best metrics to wandb
                if use_wandb:
                    wandb.run.summary["best_val_loss"] = best_val_loss
                    wandb.run.summary["best_val_recall_at_5"] = recall_at_5
                    wandb.run.summary["best_epoch"] = epoch + 1

            # Save periodic checkpoint (for Colab resilience)
            if (epoch + 1) % cfg["save_every_n_epochs"] == 0:
                save_checkpoint(
                    model,
                    optimizer,
                    epoch,
                    val_loss,
                    str(output_dir / f"checkpoint_epoch_{epoch + 1}.pt"),
                    scaler,
                    scheduler,
                )

        # Save final model
        save_checkpoint(
            model,
            optimizer,
            cfg["epochs"] - 1,
            val_loss,
            str(output_dir / "final_model.pt"),
            scaler,
            scheduler,
        )

        logger.info(f"Training complete. Best Val Loss: {best_val_loss:.4f}")

    finally:
        # Always finish wandb run (even on error/interrupt)
        if use_wandb:
            wandb.finish()

    return model


if __name__ == "__main__":
    main()
