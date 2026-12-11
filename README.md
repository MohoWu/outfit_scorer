# Outfit Scorer

Self-trained outfit model research for Smart Wardrobe, an iOS app with on-device inference.
The product supports wardrobe management, image or text similarity search, and outfit recommendations from one or a few seed items.
Outfit scoring uses the model assets in this directory.
All product model inference must run on the user's device, with no backend API in the current scope.

This directory is a separate Git repository.
Its Python training and evaluation code remains available, while the FastAPI serving layer and Vertex AI deployment automation have been retired.
Cloud storage may still be used by existing training notebooks to load data; it is not a product inference service.

## Retained models and tools

| Path | Purpose |
| --- | --- |
| `models/outfit_compatibility.py` | Context-aware candidate scoring, hierarchical listwise loss, and failure prediction. |
| `models/train_outfit_compatibility.py` | Compatibility model training, validation, and checkpoint saving/loading. |
| `models/outfit_transformer.py` | Six-slot embedding prediction experiment, local inference engine, and model saving helpers. |
| `models/train_outfit_transformer.py` | Transformer training, dynamic masking, validation, and checkpoint management. |
| `models/colab_train_*.ipynb` | Existing training notebooks and experiments. |
| `checkpoints/` | Local model artifacts, when present. |
| `plans/`, `reflection.md` | Historical model design notes and experimental findings. |

Existing experiments use 768-dimensional Marqo-FashionSigLIP embeddings.
That historical embedding choice and the six-slot prediction approach do not settle the iOS embedding model or recommendation architecture.
The compatibility scorer supports masked context pooling or transformer aggregation, then scores candidates against the context.
The transformer predicts embeddings for masked clothing slots and includes a local inventory-based inference engine.

## Installation

From this directory, create a dedicated Python environment and install the model package:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[training]'
```

The `training` extra includes Weights & Biases, imported by the transformer trainer, and Google Cloud Storage for existing notebooks.
`python -m pip install -r requirements.txt` installs the same model and training dependencies without installing the package.
Notebook environments can require additional notebook-specific packages.
No serving or deployment commands are installed.

## Training and evaluation

Review the `CONFIG` dictionaries in each training script before running them from this directory:

```bash
python models/train_outfit_compatibility.py
python models/train_outfit_transformer.py
```

Both trainers include validation loops and checkpoint support.
Select local input paths, output paths, device settings, and validation splits explicitly.
The transformer trainer's existing configuration enables Weights & Biases logging; set `use_wandb` to `False` for local training without online experiment logging.
These commands train models and can write checkpoints; they are not smoke tests.

The compatibility trainer expects an `inventory.json` mapping item IDs to embedding/category records and a `relationships.json` array with context IDs, positives, good matches, hard negatives, failure targets, and target category labels.
The transformer trainer expects the same inventory format plus an `outfits.json` array of item-ID arrays.
See each trainer's module docstring for the exact data schema.
The root repository's retained outfit labeling and conversion experiments prepare these datasets.

## Model saving and on-device work

Keep the training checkpoints and `OutfitTransformer.save_with_code()` helper, which saves Hugging Face weights, configuration, and model source for later reuse.
Local model loading and inventory retrieval helpers remain in `models/outfit_transformer.py`.
These are Python research and model saving interfaces, not a verified iOS export pipeline.
No Core ML conversion or device validation is established by this cleanup.
The iOS architecture, model format, retrieval corpus, and models beyond the stated outfit scorer remain open decisions.

Historical notes in `plans/` and `reflection.md` describe earlier experiments rather than current product requirements.
