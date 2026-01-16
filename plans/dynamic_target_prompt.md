
**Objective:** Upgrade the training pipeline in `train.py` to support **Dynamic Soft Targets** and **Disable Validation Split**.

**Context:** The user is training on a small dataset (~370 items) where specific "Good Match" relationships (score 0.6) must be preserved. We need to train on a **single full-dataset batch** to ensure all matching pairs are present simultaneously.

---

### **1. Configuration Updates (`train.py`)**

* **Disable Validation Split:**
* Set `val_split` to **0.0** in the `CONFIG` dictionary.
* **Reason:** We cannot afford to hide 10% of the data. Breaking links between training and validation sets prevents the model from learning specific "Good Match" relationships.


* **Increase Batch Size:**
* Set `batch_size` to **512** (or any value  total dataset size).
* **Reason:** This forces the `DataLoader` to grab every single item in the dataset for every step, ensuring the dynamic target logic always finds the partner items.



### **2. Data Loading Updates**

* **Update `OutfitDataset`:**
* Update `__getitem__` to return the `item_id` (string or int) for each sample.


* **Update `collate_fn`:**
* Preserve these IDs. Return a list `batch_ids` in the batch dictionary (do not try to tensor-ize strings).



### **3. Dynamic Target Logic (`train.py`)**

Implement a helper function to construct the target matrix on-the-fly inside the training loop. This replaces the static matrix approach.

**A. Helper Function:**

```python
def build_dynamic_targets(
    batch_ids: list,
    good_match_lookup: dict,
    device: torch.device
) -> Tensor:

```

* **Input:** `batch_ids` (List of IDs in current batch), `good_match_lookup` (Dictionary mapping `anchor_id` -> `list[match_ids]`).
* **Logic:**
1. Initialize a zero matrix of shape (N, N).
2. Iterate through `batch_ids` by index  (the anchor).
3. Look up known matches for `batch_ids[i]` in `good_match_lookup`.
4. For each known match, check if it exists in `batch_ids` at index .
5. If found, set `matrix[i, j] = 0.6`.


* **Output:** The custom target tensor on the correct device.

**B. Integration:**


* Update `train_epoch` to accept `good_match_lookup`.
* Inside the loop, call `build_dynamic_targets` for every batch and pass the result to `compute_batch_loss`.

### **4. Deliverables**

1. **Updated Code:** The modified `train.py` with the new config, dataset logic, and target builder.
