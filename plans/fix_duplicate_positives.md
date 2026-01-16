

**Objective:** Fix "False Negative Collisions" caused by duplicate positive items in the batch.

**Problem:** The current logic assumes only diagonal pairs (i, i) are positive. However, if the same item appears at index i and index j (e.g., "Pants A" matches both "Shirt A" and "Shirt B"), the matrix blindly labels (i,j) as 0.0. This creates contradictory labels (1.0 vs 0.0) for the exact same item-context pair.

**Task 1: Update `compute_batch_loss` (`outfit_compatibility.py`)**

1. **Add Argument:** Update signature to accept `pos_item_ids` (Tensor or List).
2. **Construct "Collision-Aware" Targets:**
* Instead of just setting the diagonal to 1.0, compute a full boolean mask based on IDs.
* **Logic:**
```python
# Expand IDs to create an (N, N) equality grid
# shape: (N, 1) == (1, N) -> (N, N) boolean matrix
id_match_mask = pos_item_ids.unsqueeze(1) == pos_item_ids.unsqueeze(0)

```


* Initialize `targets` with zeros (or your custom weights).
* Set `targets[id_match_mask] = 1.0`.
* *Note:* This automatically handles the diagonal (since i = i) AND the off-diagonal duplicates (where i!=j but Item j == Item j).


3. **Update Weight Matrix `W`:**
* Ensure the "Positive Weight" (N) is applied to *all* cells where `id_match_mask` is True, not just the diagonal.



**Task 2: Update `train.py**`

Update OutfitDataset: make it intialise with a dictionary with 'sample', 'good_matches' and 'positives' field. The positives contains the index {i, js} where target 1 should be set.



**Task 3: Keep Previous Improvements**

* Retain the **Weighted Mean Loss** reduction.
* Retain the **No Hard Negatives** simplification (keep ignoring them for now).