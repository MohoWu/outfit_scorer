
**Objective:** Implement **Explicit Weighted Mean Loss** to fix optimization instability and target distortion.

**Context:**

* The model suffers from class imbalance (few positives, many negatives).
* Previous methods (`pos_weight`, `sum` reduction) caused loss explosion or distortion of "0.6" soft targets.
* **Crucial:** The dataset size (314) is smaller than the config `batch_size` (512). The code must dynamically handle the actual batch size `N` from the input tensors to avoid shape mismatches.

**Task:** Rewrite `compute_batch_loss` in `outfit_compatibility.py`.

**Implementation Logic:**

1. **Get Actual Batch Size:**
* `N = logits.shape[0]` (Do **not** use `config.batch_size`).
* `device = logits.device`


2. **Define Weights Dynamically:**
* **Negative Weight:** 1.0
* **Positive Weight:** `float(N)` (Balances 1 vs N).
* **Good Match Weight:** `float(N) * 0.8`.


3. **Construct Weight Matrix `W` (N, N+1):**
* Initialize `W` with ones: `torch.ones_like(logits)`.
* **Diagonal (Positives):** Set the diagonal of the first  block to `Positive Weight`.
* `W[:, :N].diagonal().fill_(N)`


* **Custom Targets (Good Matches):**
* Create a boolean mask where `custom_targets > 0.0` AND `custom_targets < 0.99`.
* Apply `Good Match Weight` to `W` at these positions.
* *Note:* Ensure `custom_targets` is trimmed to the current batch size `N` if necessary.


4. **Compute Weighted Loss:**
* `raw_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')`
* `weighted_loss = raw_loss * W`
* `final_loss = weighted_loss.sum() / W.sum()`


5. **Return:** `final_loss`.

