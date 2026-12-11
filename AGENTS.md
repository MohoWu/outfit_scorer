# Repository guidelines

## Product scope

Smart Wardrobe is an iOS app for wardrobe management, image or text similarity search, and outfit recommendations from seed items.
Outfit scoring uses the self-trained model assets here.
All product inference runs on the user's device.
The previous serving API and Vertex AI deployment layer are retired.
Do not assume an iOS architecture, search corpus, or model choice beyond the stated outfit scorer.

## Structure and development

- `models/` contains model definitions, training entrypoints, validation loops, model saving helpers, and training notebooks.
- `checkpoints/` holds local model artifacts when present.
- `plans/` and `reflection.md` preserve historical model research.
- This directory is a separate Git repository; inspect its working tree independently of the parent.

Create a local environment with `python -m venv .venv` and install with `python -m pip install -e '.[training]'`.
Run `python models/train_outfit_compatibility.py` or `python models/train_outfit_transformer.py` only after reviewing data paths and training configuration.
Use synthetic local inputs for smoke checks when training data or checkpoints are unavailable.
Training notebooks may use cloud storage for data preparation, but product inference must remain on-device.

## Engineering conventions

- Follow PEP 8, with 4-space indentation and explicit imports.
- Use `snake_case` for functions, variables, and files, and `PascalCase` for classes.
- Prefer public type hints and clear docstrings.
- Preserve training, evaluation, export helpers, valuable data, checkpoints, and experiments unless removal is explicitly authorized.
- Raise uncertain keep/delete decisions before deleting ambiguous assets.
- Never commit credentials or tokens, and preserve local secret files during cleanup.
- Never manually edit generated files or `CHANGELOG.md`.
- Use a plain dash rather than an em dash.
- Put each full sentence on its own physical line when substantially editing long Markdown files.

## Validation and review

Validate touched Python files and run synthetic model forward, save/load, and retrieval smoke checks where relevant.
The parent repository contains focused smoke tests for the retained research path.
No dedicated training benchmark or device validation is implied by those checks.
Do not launch training or cloud operations as incidental validation.
Keep changes focused and document purpose, retained assets, validation, and unresolved decisions.
Do not commit or push unless asked, and never add the agent as a commit co-author.
