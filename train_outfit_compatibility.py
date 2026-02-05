"""
Training script for OutfitCompatibilityModel with Listwise Hierarchical Ranking.

Usage (Colab/Notebook):
    1. Modify the CONFIG dictionary below
    2. Run the cell or: %run train.py

Data Schema:
    inventory.json: {
        "item_id": {
            "embedding": [float, ...],  # 768-dim
            "category": "string"
        }
    }

    relationships.json: [
        {
            "context_ids": ["id1", "id2", ...],
            "positives": ["id3"],           # Label 3
            "good_matches": ["id4"],        # Label 2
            "hard_negatives": ["id5"],      # Label 0
            "failure_targets": [[0,1,0,0,0], ...],  # Per hard_neg
            "target_category": "bottom"     # For random sampling
        }
    ]
"""

import json
import logging
import random
from pathlib import Path
from typing import Optional

import torch

# =============================================================================
# CONFIGURATION - Modify these parameters directly
# =============================================================================
CONFIG = {
    "inventory_path": "data/inventory.json",  # Path to inventory JSON file
    "relationships_path": "data/relationships.json",  # Path to relationships JSON file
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
    "num_failure_classes": 5,  # Number of failure reason classes for multi-label prediction
    "failure_loss_weight": 5.0,  # Weight for failure prediction loss
}
# =============================================================================
from functools import partial
from torch import Tensor
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim.lr_scheduler import CosineAnnealingLR

from outfit_compatibility import OutfitCompatibilityModel, compute_listwise_loss


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True
)
logger = logging.getLogger(__name__)


class OutfitDataset(Dataset):
    """
    Dataset for outfit compatibility training with listwise ranking.

    Uses separate inventory and relationships files for dynamic negative sampling.
    """

    def __init__(
        self,
        inventory_path: str,
        relationships_path: str,
        embed_dim: int = 768,
        num_failure_classes: int = 5,
    ):
        self.embed_dim = embed_dim
        self.num_failure_classes = num_failure_classes

        # Load inventory
        with open(inventory_path, "r") as f:
            self.inventory: dict = json.load(f)

        # Convert embeddings to tensor dict
        self.embeddings: dict[str, Tensor] = {
            item_id: torch.tensor(item["embedding"], dtype=torch.float32)
            for item_id, item in self.inventory.items()
        }

        # Build category index: category -> list of item_ids
        self.category_index: dict[str, list[str]] = {}
        for item_id, item in self.inventory.items():
            category = item["category"]
            if category not in self.category_index:
                self.category_index[category] = []
            self.category_index[category].append(item_id)

        # Compute max_k: max category size (for padding target)
        self.max_k = max(len(ids) for ids in self.category_index.values())

        # Load relationships
        with open(relationships_path, "r") as f:
            self.samples: list[dict] = json.load(f)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]

        # 1. Context Processing
        context_ids = sample["context_ids"]
        context_items = torch.stack([self.embeddings[id] for id in context_ids])
        # Shape: (S, D)

        # 2. Candidate Assembly with Labels
        candidates = []
        labels = []
        failure_targets_list = []

        # Track used IDs to avoid duplicates
        used_ids = set(context_ids)

        # Add Positives (Label 3)
        for id in sample.get("positives", []):
            candidates.append(self.embeddings[id])
            labels.append(3)
            failure_targets_list.append(torch.zeros(self.num_failure_classes))
            used_ids.add(id)

        # Add Good Matches (Label 2)
        for id in sample.get("good_matches", []):
            candidates.append(self.embeddings[id])
            labels.append(2)
            failure_targets_list.append(torch.zeros(self.num_failure_classes))
            used_ids.add(id)

        # Add Hard Negatives (Label 0)
        hard_negs = sample.get("hard_negatives", [])
        failure_targets = sample.get("failure_targets", [])
        for i, id in enumerate(hard_negs):
            candidates.append(self.embeddings[id])
            labels.append(0)
            if i < len(failure_targets):
                failure_targets_list.append(
                    torch.tensor(failure_targets[i], dtype=torch.float32)
                )
            else:
                failure_targets_list.append(torch.zeros(self.num_failure_classes))
            used_ids.add(id)

        # 3. Dynamic Negative Sampling (Label 1)
        target_category = sample["target_category"]
        category_items = self.category_index.get(target_category, [])
        available = [id for id in category_items if id not in used_ids]

        num_needed = self.max_k - len(candidates)
        if num_needed > 0 and available:
            sampled = random.sample(available, min(num_needed, len(available)))
            for id in sampled:
                candidates.append(self.embeddings[id])
                labels.append(1)
                failure_targets_list.append(torch.zeros(self.num_failure_classes))

        # 4. Stack tensors
        candidate_items = torch.stack(candidates)  # (K, D)
        labels_tensor = torch.tensor(labels, dtype=torch.long)  # (K,)
        failure_targets_tensor = torch.stack(failure_targets_list)  # (K, num_classes)

        return {
            "context_items": context_items,  # (S, D)
            "candidate_items": candidate_items,  # (K, D)
            "labels": labels_tensor,  # (K,)
            "failure_targets": failure_targets_tensor,  # (K, num_classes)
        }


def collate_fn(batch: list[dict], max_k: int) -> dict:
    """
    Collate function for listwise ranking.

    Pads candidates to max_k, labels with -1 (ignore index).
    """
    B = len(batch)
    embed_dim = batch[0]["candidate_items"].shape[-1]
    num_classes = batch[0]["failure_targets"].shape[-1]

    # Find max context length in batch
    max_ctx = max(b["context_items"].shape[0] for b in batch)

    # Initialize padded tensors
    context_padded = torch.zeros(B, max_ctx, embed_dim)
    context_mask = torch.ones(B, max_ctx, dtype=torch.bool)  # True = padding (ignore)
    candidates_padded = torch.zeros(B, max_k, embed_dim)
    labels_padded = torch.full((B, max_k), -1, dtype=torch.long)  # -1 = ignore
    failure_targets_padded = torch.zeros(B, max_k, num_classes)

    for i, b in enumerate(batch):
        # Context
        ctx_len = b["context_items"].shape[0]
        context_padded[i, :ctx_len] = b["context_items"]
        context_mask[i, :ctx_len] = False  # Valid positions

        # Candidates
        k = b["candidate_items"].shape[0]
        candidates_padded[i, :k] = b["candidate_items"]
        labels_padded[i, :k] = b["labels"]
        failure_targets_padded[i, :k] = b["failure_targets"]

    return {
        "context_items": context_padded,  # (B, max_S, D)
        "context_mask": context_mask,  # (B, max_S)
        "candidate_items": candidates_padded,  # (B, max_K, D)
        "labels": labels_padded,  # (B, max_K)
        "failure_targets": failure_targets_padded,  # (B, max_K, num_classes)
    }


def train_epoch(
    model: OutfitCompatibilityModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    failure_loss_weight: float = 5.0,
) -> float:
    """Train for one epoch with listwise ranking. Returns average loss."""
    model.train()
    total_loss = 0.0

    for batch in dataloader:
        context = batch["context_items"].to(device)
        context_mask = batch["context_mask"].to(device)
        candidates = batch["candidate_items"].to(device)
        labels = batch["labels"].to(device)
        failure_targets = batch["failure_targets"].to(device)

        optimizer.zero_grad()

        scores, failure_logits = model.forward_train(context, candidates, context_mask)

        loss = compute_listwise_loss(
            scores,
            labels,
            failure_logits,
            failure_targets,
            failure_loss_weight=failure_loss_weight,
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


@torch.no_grad()
def validate(
    model: OutfitCompatibilityModel,
    dataloader: DataLoader,
    device: torch.device,
    failure_loss_weight: float = 5.0,
) -> float:
    """Validate the model. Returns average loss."""
    model.eval()
    total_loss = 0.0

    for batch in dataloader:
        context = batch["context_items"].to(device)
        context_mask = batch["context_mask"].to(device)
        candidates = batch["candidate_items"].to(device)
        labels = batch["labels"].to(device)
        failure_targets = batch["failure_targets"].to(device)

        scores, failure_logits = model.forward_train(context, candidates, context_mask)
        loss = compute_listwise_loss(
            scores,
            labels,
            failure_logits,
            failure_targets,
            failure_loss_weight=failure_loss_weight,
        )

        total_loss += loss.item()

    return total_loss / len(dataloader)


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


def main(config: Optional[dict] = None):
    """
    Main training function.

    Args:
        config: Optional config dict. If None, uses global CONFIG.
    """
    cfg = config or CONFIG

    # Set seed for reproducibility
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])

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

    # Load data
    logger.info(
        f"Loading data from {cfg['inventory_path']} and {cfg['relationships_path']}"
    )
    dataset = OutfitDataset(
        inventory_path=cfg["inventory_path"],
        relationships_path=cfg["relationships_path"],
        embed_dim=cfg["embed_dim"],
        num_failure_classes=cfg["num_failure_classes"],
    )
    logger.info(f"Dataset size: {len(dataset)}")
    logger.info(f"Max candidates per sample (max_k): {dataset.max_k}")

    # Create collate_fn with max_k bound
    collate_fn_with_max_k = partial(collate_fn, max_k=dataset.max_k)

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
            collate_fn=collate_fn_with_max_k,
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
        collate_fn=collate_fn_with_max_k,
        num_workers=0,  # Set to 0 for Colab compatibility
        pin_memory=(device.type == "cuda"),
    )

    # Model
    model = OutfitCompatibilityModel(
        embed_dim=cfg["embed_dim"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        num_failure_classes=cfg["num_failure_classes"],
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
        # Train with listwise ranking
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            failure_loss_weight=cfg["failure_loss_weight"],
        )

        # Validate (if validation loader exists)
        if val_loader is not None:
            val_loss = validate(model, val_loader, device, cfg["failure_loss_weight"])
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
