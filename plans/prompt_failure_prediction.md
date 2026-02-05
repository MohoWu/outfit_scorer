**Objective:** Implement **4-Tier Hierarchical Ranking** with **Failure Reason Prediction**.

**Context:**
We are refining the Outfit Compatibility Model to enforce a strict preference hierarchy and learn explicit failure reasons.
The Hierarchy (Best to Worst):

1. **Positives** (Diagonal / Collisions)
2. **Good Matches** (Lookup Table)
3. **In-Batch Negatives** (Random items, excluding the above)
4. **Hard Negatives** (Explicitly provided column)

**Task 1: Update `OutfitCompatibilityModel` (`outfit_compatibility.py`)**

1. Update __init__
We are removing self.scoring_head and replacing it with three components:

mlp_backbone: The shared brain that learns high-level features.
```python
# 1. SHARED BACKBONE ("The Brain")
        # Processes raw features into a shared concept vector.
        # Input: concat(product, diff, dot_prod) -> 2 * embed_dim + 1
        self.mlp_backbone = nn.Sequential(
            nn.Linear(2 * embed_dim + 1, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            # Compress to a compact latent representation
            nn.Linear(mlp_hidden, mlp_hidden // 2), 
            nn.ReLU(),
            nn.Dropout(dropout) 
        )
```

score_head: The original task (predicting compatibility).
```python
# 2. SCORE HEAD (Task A)
        # Predicts the compatibility scalar.
        self.score_head = nn.Linear(mlp_hidden // 2, 1)
```

failure_classifier: The new task (predicting why it failed).
```python
# Predicts the reason for failure (Multi-Label).
        self.failure_classifier = nn.Linear(mlp_hidden // 2, num_failure_classes)
```


2. Add forward_train Method
We need a dedicated method for training that returns both outputs. This allows the loss function to calculate both ranking loss and classification loss.

3. Update score Method (Crucial)
You must update the score method. The old one references self.scoring_head, which no longer exists. If you forget this, inference will crash.


**Task 2: Rewrite `compute_batch_loss` (`outfit_compatibility.py`)**

Implement the **4-Tier Cascading Loss**.

**Step 1: Score Computation**

* `all_scores`:  similarity matrix (Context vs In-Batch Items).
* `hard_neg_scores`:  vector (Context vs Explicit Hard Negative).

**Step 2: Define Sets (Masking)**
For each row  (Context), define four valid sets of scores:

1. **Set P (Positives):** Indices where `pos_collision_mask` is True OR `i == j`.
2. **Set G (Good Matches):** Indices where `good_match_mask` is True.
3. **Set R (Random/In-Batch):** Indices NOT in Set P AND NOT in Set G.
4. **Set H (Hard Negatives):** The explicit scalar `hard_neg_scores[i]`.

**Step 3: Aggregation & Loss Calculation**
Iterate through the batch (or use vectorized masking) to compute terms. Handle empty sets gracefully (e.g., if no Good Matches exist for a row, skip that link in the chain).

* **Link 1: Pos > Good**
* `min(Set P) > max(Set G) + 0.3`
* *Logic:* The worst Positive must beat the best Good Match.


* **Link 2: Good > Random**
* `min(Set G) > max(Set R) + 0.1`
* *Logic:* The worst Good Match must beat the best Random Item.
* *Fallback:* If Set G is empty, enforce `min(Set P) > max(Set R) + 0.4`.


* **Link 3: Random > Hard**
* `min(Set R) > Set H + 0.1`
* *Logic:* **Crucial:** The *worst* random item (lowest score in batch) must still be better than the Explicit Hard Negative. This treats the Hard Negative as the "Absolute Floor."



**Step 4: Auxiliary Failure Prediction**

* **Inputs:** `failure_targets` (B, 5), `has_failure_mask` (B,).
* **Forward:** Compute `failure_logits` for the **Hard Negative** inputs (since those are the ones with reasons).
* **Loss:** `BCEWithLogitsLoss` (Multi-Label) only on rows where `has_failure_mask` is True.
* **Weighting:** Scale this loss component significantly (e.g., `alpha = 5.0`) so it affects the gradient despite being sparse.

**Return:** `Sum(Ranking_Losses) + Weighted_Aux_Loss`.

**Task 3: Update `train.py**`

* Ensure `failure_targets` (multi-hot) are loaded and passed to the training step.
* Update `collate_fn` to handle the new auxiliary labels.

---