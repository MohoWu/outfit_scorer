
**Objective:** Update the `compute_batch_loss` function in `outfit_compatibility.py` to fix "Class Imbalance Collapse" using **Element-Wise Weighting**.

**Context:**
The model's scores are collapsing to near-zero because negatives vastly outnumber positives. We need to counter this by assigning high weights to the rare positive signals.

* The user specifically wants "Good Matches" (0.6 targets) to have **80%** of the weight of "Perfect Matches" (1.0 targets).

**Implementation Steps:**

Refactor `compute_batch_loss` to compute a `loss_weight` matrix (N, N+1) dynamically:

1. **Determine Base Weight:**
* Calculate `pos_scale = N` (where N is batch size). This balances the 1 positive against N-1 negatives.


1. **Initialize Weight Matrix:**
* Create `loss_weights` of shape (N, N+1) filled with **1.0** (for the negatives).


3. **Apply Perfect Match Weights (Diagonal):**
* For the diagonal elements  of the in-batch block, set `loss_weights[i, i] = pos_scale`.


4. **Apply Good Match Weights (Custom Targets):**
* Identify indices where `custom_targets` (if provided) is approximately **0.6** (or simply > 0 and < 1>).
* For these specific cells, set `loss_weights[i, j] = pos_scale * 0.8`.


5. **Compute Loss:**
* Pass this matrix to the loss function:
`F.binary_cross_entropy_with_logits(logits, targets, weight=loss_weights)`



**Deliverables:**

* The updated `compute_batch_loss` function.
* (Optional) A verification print in the `__main__` block showing the weight values for a Diagonal cell vs. a Good Match cell.