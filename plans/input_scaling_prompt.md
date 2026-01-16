**Objective:** Finalize the `OutfitCompatibilityModel` architecture and training logic to fix the "High-Similarity Plateau."

**Context:**
The model currently plateaus at a loss of ~0.59.

* **Root Cause:** The input embeddings are highly similar (cosine similarity ~0.7+), making the difference between Positive (1.0) and Negative (0.0) signals too weak for the MLP to detect easily.
* **Fix Strategy:** We will artificially amplify the signal (Input Scaling), provide the global similarity score explicitly (Dot Product Feature), and soften the negative labels (Label Smoothing) to reduce confusion.

---

### **Task 1: Update `OutfitCompatibilityModel` (`outfit_compatibility.py`)**

1. **Add Input Scaling:**
* In `__init__`, add a learnable parameter: `self.input_scale = nn.Parameter(torch.tensor(20.0))`.
* *Reason:* This magnifies the tiny differences between 0.71 and 0.75 similarity into larger gradients the model can use.


2. **Enforce Normalization:**
* In the `score` method, apply `context_vec = F.normalize(context_vec, p=2, dim=-1)` immediately.
* *Note:* `candidate_vec` is already normalized, but applying it to `context_vec` ensures valid cosine geometry.


3. **Upgrade Scoring Features (The "Global Summary"):**
* In `score`, **before** computing features, scale the inputs:
```python
context_vec = context_vec * self.input_scale
candidate_vec = candidate_vec * self.input_scale

```


* Compute the element-wise product: `product = context_vec * candidate_vec`.
* Compute the explicit dot product (sum): `dot_prod = torch.sum(product, dim=-1, keepdim=True)`.
* Concatenate **three** features: `combined = torch.cat([product, diff, dot_prod], dim=-1)`.
* Update `self.scoring_head` first layer to accept input dimension `2 * embed_dim + 1`.



---

### **Task 2: Update `compute_batch_loss` (`outfit_compatibility.py`)**

Refactor to add **Label Smoothing** while preserving the **Weighted Mean** and **Collision Mask** logic.

1. **Label Smoothing:**
* Initialize the `targets` matrix with **0.05** instead of `0.0`.
* *Reason:* "Hard Negatives" have similarity ~0.7. Forcing them to 0.0 creates large error gradients. Target 0.05 tells the model "It's okay if this score is slightly non-zero."
