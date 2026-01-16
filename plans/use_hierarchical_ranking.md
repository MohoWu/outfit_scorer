
**Objective:** Implement **Hierarchical Margin Ranking Loss** (`Positive > Good > Negative`).

**Context:**
The user wants to enforce a strict ordering of preference.

* **Rank 1:** True Positive (Diagonal / Collisions)
* **Rank 2:** Good Matches (Custom Targets from lookup)
* **Rank 3:** Hard/Random Negatives
* **Constraint:** "Good Matches" are sparse (not every item has one). The code must handle this dynamically.

**Task 1: Update `compute_batch_loss` (`outfit_compatibility.py`)**

Implement the hierarchical logic using `F.margin_ranking_loss`.

**Steps:**

1. **Prepare Scores:**
* `pos_scores`: Scores for True Positives (N, ).
* `neg_scores`: Scores for Mined Hard Negatives (N, ).
* `all_scores`: The full (N, N) score matrix.


2. **Loss 1: The Baseline (Positive > Negative)**
* `loss_base = F.margin_ranking_loss(pos_scores, neg_scores, target=1, margin=0.3)`
* *Note:* Enforces the strongest separation.


3. **Identify Good Matches:**
* Input `good_match_mask`: Boolean (N, N) where True = "Good Match".
* **If `good_match_mask.sum() == 0`:** (No good matches in this batch)
* `total_loss = loss_base`


* **Else:**
* **Extract Scores:**
* `good_scores = all_scores[good_match_mask]` (Flattened list of all good match scores).
* Get indices of rows involved: `rows, cols = good_match_mask.nonzero(as_tuple=True)`.
* `associated_pos_scores = pos_scores[rows]` (The perfect match for that specific row).
* `associated_neg_scores = neg_scores[rows]` (The hard negative for that specific row).


* **Loss 2: Positive > Good (Fine-grained separation)**
* `loss_pos_vs_good = F.margin_ranking_loss(associated_pos_scores, good_scores, target=1, margin=0.1)`
* *Reason:* Positives should be slightly better than Good matches.


* **Loss 3: Good > Negative (Clear separation)**
* `loss_good_vs_neg = F.margin_ranking_loss(good_scores, associated_neg_scores, target=1, margin=0.2)`
* *Reason:* Good matches must be clearly better than Garbage.


* **Combine:** `total_loss = loss_base + loss_pos_vs_good + loss_good_vs_neg`

