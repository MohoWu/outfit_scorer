
**Objective:** Refine the `OutfitCompatibilityModel` training logic. We are switching from a standard classification approach to a **Soft-Target Binary Cross Entropy** approach.

**Goal:** The model should learn that specific pairs in the batch (e.g., "Good Matches") can have partial compatibility scores (e.g., 0.6) instead of just binary 0 or 1.

---

### **1. Architecture Updates (`outfit_compatibility.py`)**

* **Inference Helper:** Add a method `predict_proba(context, candidate)` that runs the forward pass and applies `torch.sigmoid()` to the output logits.

---

### **2. Training Logic Updates (`train.py` / Loss Function)**

Please implement the `compute_batch_loss` function with the following signature and logic.

**Note:** Remove any previous `ignore_mask` logic. We will handle special cases via the `custom_targets` matrix.

```python
def compute_batch_loss(
    model, 
    context_embeddings: Tensor, 
    pos_item_embeddings: Tensor, 
    hard_neg_embeddings: Tensor, 
    custom_targets: Optional[Tensor] = None
) -> Tensor:

```

**Step-by-Step Implementation Logic:**

1. **Compute In-Batch Logits (N x N) :**
* Calculate the similarity scores between all `context_embeddings` and all `pos_item_embeddings` in the batch.


2. **Compute Hard Negative Logits (N x 1):**
* Calculate scores for the specific `context[i]` vs `hard_neg[i]` pairs.


3. **Concatenate Logits (N x N+1):**
* Combine them: `logits = torch.cat([in_batch_logits, hard_neg_logits], dim=1)`.


4. **Construct Target Matrix (N x N+1):**
* **Diagonal (Positives):** The diagonal elements  of the first N columns must be **1.0**.
* **Off-Diagonal (In-Batch Negatives):**
* *Default:* If `custom_targets` is `None`, all off-diagonal elements are **0.0**.
* *Custom:* If `custom_targets` is provided (shape N x N), use it to populate the first N columns. This allows the caller to specify that certain off-diagonal pairs (accidental matches) have a target of **0.6** instead of 0.0.


* **Hard Negatives (Last Column):** This column must always be **0.0**.


5. **Compute Loss:**
* Return `F.binary_cross_entropy_with_logits(logits, targets)`.



---

### **3. Deliverables**

1. **Updated Code:** The full `compute_batch_loss` function.
2. **Verification Block (`__main__`):**
* Create a dummy batch (N = 4).
* Create a `custom_targets` matrix where the diagonal is 1.0, but specifically set `custom_targets[0, 2] = 0.6` (simulating that Outfit 0 is a partial match for Item 2).
* Run the loss function.
* Print the final `targets` tensor used inside the function to verify that:
* (0, 0) is **1.0**.
* (0, 2) is **0.6**.
* The last column (Hard Negs) is **0.0**.