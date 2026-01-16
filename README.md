# Outfit Scorer

A deep learning project that builds a **Context-Aware Compatibility Re-ranker for Fashion Outfits**. The system scores how well a candidate clothing item fits into an existing partial outfit using pre-computed deep embeddings.

## Problem Statement

Given some items already selected for an outfit, rank candidate items to find the best matching next item to add.

## Technologies

- **PyTorch** (2.0+) - Core deep learning framework
- **Transformers** - For context aggregation
- **Marqo-FashionSiglip** - Pre-computed 768-dimensional embeddings
- **Google Cloud Storage** - Data loading (for Colab training)

## Architecture

### OutfitCompatibilityModel

The main neural network consists of three components:

1. **Learnable Input Scale** - Amplifies small embedding differences (initialized at 20.0)

2. **Context Encoder** - Two modes available:
   - **Transformer Mode** (`num_layers > 0`): Multi-head transformer encoder with learnable [CLS] token and positional encoding
   - **Bypass Mode** (`num_layers = 0`): Simple masked mean pooling of context items

3. **Compatibility Scoring Head** - MLP that takes context vector and candidate vector, computes element-wise product, absolute difference, and dot product, then outputs a compatibility score

### Hierarchical Margin Ranking Loss

The loss function implements a strict ranking hierarchy:
- **Rank 1:** True Positives (diagonal + positive collisions)
- **Rank 2:** Good Matches (sparse matches from lookup tables)
- **Rank 3:** Hard/Random Negatives

## Project Structure

```
outfit_scorer/
├── outfit_compatibility.py    # Core model + loss function
├── train.py                   # Training script & dataset handling
├── colab_train.ipynb          # Google Colab notebook for training
├── reflection.md              # Technical reflection on debugging journey
├── requirements.txt           # Dependencies
├── checkpoints/               # Saved model checkpoints
└── plans/                     # Planning documents
```

## Data Format

Expected JSON structure:

```json
{
  "sample": [
    {
      "context": [[0.1, ...], [0.2, ...]],
      "positive": [0.5, ...],
      "hard_negative": [0.7, ...]
    }
  ],
  "good_matches": {
    "0": [2, 5, 8]
  },
  "positives": {
    "0": [10, 15]
  }
}
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Training

```bash
python train.py
```

Or use the Colab notebook `colab_train.ipynb` for cloud training with Google Cloud Storage.

### Configuration

Key training parameters (in `train.py`):
- Batch size: 512
- Epochs: 200
- Learning rate: 1e-3
- Gradient clipping: max_norm=1.0

## Key Features

- **Hierarchical Ranking** - Uses margin ranking loss instead of binary classification to handle similar embeddings
- **Collision-Aware Training** - Handles duplicate positive items in batches from small datasets
- **Good Match Detection** - Supports soft target values for acceptable alternatives
- **Flexible Architecture** - Supports both transformer and bypass modes
- **In-Batch Negative Mining** - Computes full NxN score matrix for all pairwise combinations

## License

MIT
