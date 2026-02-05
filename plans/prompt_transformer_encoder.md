**ROLE:**
You are a Senior Deep Learning Engineer. Your goal is to implement a complete PyTorch training pipeline for a "Fashion BERT" outfit generation model.

**PROJECT OVERVIEW:**
We are building a model that completes outfits based on partial inputs. The core data consists of outfit lists (Item IDs), which map to pre-computed SigLIP embeddings (dim 768).

**CONSTANTS:**
- **Embedding Dimension:** 768
- **Sequence Length:** 6 Slots
  - Slot 0: Top/Dress (Main Body)
  - Slot 1: Layering Top (Optional)
  - Slot 2: Bottom (Must be <EMPTY> if Slot 0 is Dress)
  - Slot 3: Outerwear (Optional)
  - Slot 4: Shoes (Mandatory)
  - Slot 5: Bag (Mandatory)
- **Batch Size:** 32 (adjustable)
- **Learning Rate:** 1e-4

**PART 1: DATA PREPARATION STRATEGY**
Please provide a guide and a helper class `OutfitDataset` that prepares the data:
1. **Raw Data Structure:** Assume the input is a list of lists: `[[item_id_A, item_id_B, ...], ...]`.
2. **Preprocessing Logic:**
   - Map every `item_id` to its cached SigLIP tensor.
   - **Padding:** If an outfit is missing an optional item (e.g., no Outerwear), fill that slot with the specific `empty_token` (which we will learn).
   - **Validation:** Ensure "Dress" outfits have the "Bottom" slot set to `<EMPTY>`.
   - **Output:** The dataset should yield a clean tensor of shape `(6, 768)` for each outfit.

**PART 2: MODEL ARCHITECTURE**
Implement `OutfitTransformer` with:
- `nn.TransformerEncoder` as the backbone.
- **Learned Tokens:**
  - `mask_token` (1, 768)
  - `empty_token` (1, 768) -> *Initialize this near zero or with small noise.*
- **Learned Positional Encodings:**
  - `slot_embeddings` (6, 768)
  - **Forward Pass Logic:** `x = item_embeddings + slot_embeddings`

**PART 3: TRAINING COMPONENTS**
1. **Collator (`DynamicMaskCollator`):**
   - For every batch, randomly pick an integer `N` (1 to 5).
   - Randomly mask `N` items in the sequence with `mask_token`.
   - Return `inputs`, `targets` (original vectors), and `loss_mask` (boolean).

2. **Loss Function (`CosineSimilarityLoss`):**
   - Normalize predicted and target vectors.
   - Compute `1 - CosineSimilarity`.
   - Apply `loss_mask` to ensure we only grade the masked slots.

**PART 4: THE TRAINING SCRIPT**
Write a complete `train.py` script that:
1. Initializes the Model, Optimizer (AdamW), and Dataset.
2. Runs a training loop for `num_epochs`.
3. **Key Step:** Since `<EMPTY>` and `<MASK>` are learnable parameters *independent* of the SigLIP inventory, ensure they are included in the optimizer's parameter group.
4. logs the loss every 10 steps.
5. Saves the model weights (`state_dict`) at the end.

**PART 5: INFERENCE WITH ITERATIVE DECODING**
Implement the `InferenceEngine` class:
- **Input:** `seed_item_vector` and `seed_slot_index`.
- **Process:**
  1. Initialize outfit with Seed + `<MASK>`s.
  2. **Pass 1:** Predict all masks.
  3. **Greedy Step:** Find the *single* slot where the prediction is closest (Cosine Dist) to an item in the inventory.
  4. **Lock:** Fill that slot with the real inventory item.
  5. **Repeat:** Pass through model again with 2 items visible. Repeat until full.
- **Constraint:** If Slot 0 is a Dress, force Slot 2 to be `<EMPTY>`.

**DELIVERABLES:**
Put classes related to the model in outfit_transformer.py. Put logics related to training in train_outfit_transformer.py.


<!-- REFINEMENT: -->

**ROLE:**
You are a Senior PyTorch Engineer. You are refining an existing "Fashion BERT" codebase.

**CONTEXT:**
We have two working files:
1. `outfit_transformer.py`: Contains the `OutfitTransformer` model, `CosineSimilarityLoss`, and `InferenceEngine`.
2. `train_outfit_transformer.py`: Contains the `OutfitSlotDataset`, `DynamicMaskCollator`, and training loop.

**OBJECTIVE:**
Refactor the code to fix a critical logic flaw where the model never learns to predict "Empty/None" for optional slots (like Outerwear). Additionally, add a proper validation loop to measure out-of-sample performance (Loss + Recall@K).

**REQUIRED CHANGES:**

### 1. Update `train_outfit_transformer.py`

**A. Implement `validate_epoch` function:**
- Create a function `validate_epoch(model, dataloader, loss_fn, device, inventory_tensor)` that runs `model.eval()`.
- **Metrics:** Calculate `val_loss` AND `Recall@5`.
  - For every masked slot, compare the predicted vector against the full `inventory_tensor`.
  - Check if the correct item (Ground Truth) is in the top-5 nearest neighbors.
- *Note:* You will need to pass the full inventory embeddings tensor to this function.

**B. Fix the Zero-Target Crash in Training/Validation:**
- In `train_epoch` and `validate_epoch`, before calculating loss, check the `targets`.
- **Critical Fix:** If a slot is marked as `empty_mask=True`, the target vector is currently Zeros. This causes `CosineSimilarityLoss` to divide by zero (NaNs).
- **Solution:** Replace these Zero targets with `model.empty_token`.
  - Code hint: `safe_targets = torch.where(empty_mask.unsqueeze(-1), model.empty_token.expand_as(targets), targets)`

**C. Update `main()`:**
- Perform a 90/10 random split of the dataset into `train_dataset` and `val_dataset`.
- Initialize `train_loader` and `val_loader`.
- inside the loop, call `validate_epoch` after every training epoch.
- Log `Train Loss`, `Val Loss`, and `Val Recall@5`.
- Save the "Best Model" based on `Val Loss`.

### 2. Update `outfit_transformer.py`

**A. Update `InferenceEngine._find_best_match`:**
- Currently, it always returns the closest item from the inventory.
- **Logic Change:** It must be able to return `None` (Empty).
- Compare the predicted vector's distance to the `model.empty_token`.
- **Threshold:** If the prediction is closer to `empty_token` than it is to the best inventory item, return `None`.

**DELIVERABLES:**
Please rewrite the modified classes/functions. You do not need to reproduce unchanged code, but clearly indicate where the new blocks fit. Ensure the implementation is robust against DivisionByZero errors.