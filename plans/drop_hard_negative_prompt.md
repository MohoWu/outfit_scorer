**Objective:** Isolate the training failure by removing Hard Negatives and increasing model capacity.

**Diagnosis:** The user confirmed that Hard Negatives have a high cosine similarity (0.71) to Positives. The current model (MLP 256) is too small to separate these similar vectors with opposite labels, causing the loss to stall at 0.57.

**Task 1: Update `OutfitCompatibilityModel` (`outfit_compatibility.py`)**

1. **Increase Capacity:**
* Change `mlp_hidden` default from 256 to **1024**.
* Change `dropout` default to **0.0** (Force overfitting/memorization).
* *Reason:* We need a larger projection space to separate closely clustered embeddings.



**Task 2: Update `compute_batch_loss` (`outfit_compatibility.py`)**

1. **Remove Hard Negatives:**
* **Crucial:** Stop using `hard_neg_embeddings` entirely.
* Only compute logits for `context` vs `pos_items` (Shape N x N ).
* Construct the target matrix and weight matrix `W` for this (N, N) shape.
* *Reason:* We need to verify the model can learn the basic "Positive vs. Random Negative" task before introducing difficult contradictory samples.


2. **Preserve Weighted Mean Logic:**
* Keep the **Explicit Weighted Mean** reduction (`sum / W.sum()`) implemented previously. It is mathematically correct for this sparse data.
* Ensure the weights are:
* Diagonal: N
* Soft Targets (0.6): N x 0.8
* Off-Diagonal (Negatives): 1





**Task 3: Update `train.py**`

1. **Config:**
* Set `weight_decay` to **0.0**.
* Set `lr` to **1e-3** (Standard AdamW rate).
* Set `epochs` to **200** (Give it time to memorize).



---

### **What to Expect**

* **Loss:** With Hard Negatives gone, the remaining negatives are likely random (similarity ~0.0 - 0.1). The model should easily distinguish them from the Positives. The loss should crash from `0.6` to **< 0.05**.
* **Next Phase:** If this works, we will know the model is healthy. We can then re-introduce Hard Negatives *slowly* or use a different loss function (like Margin Ranking Loss) to handle the 0.71 similarity better.