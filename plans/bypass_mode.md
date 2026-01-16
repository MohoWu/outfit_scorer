**Objective:** Implement a "Bypass Mode" to isolate the training bottleneck.

**Context:**
The model (22M params) fails to memorize the dataset. We suspect the deep, randomly initialized Transformer is scrambling the input signal before it reaches the scoring head. We need to disable the Transformer and use simple Mean Pooling to verify the data is learnable.

**Task 1: Update `OutfitCompatibilityModel` (`outfit_compatibility.py`)**

1. **Modify `encode_context`:**
* Add logic to check if `self.transformer` exists or if `num_layers == 0`.
* **If `num_layers > 0`:** Keep existing Transformer logic (CLS token + Pos Encoding).
* **If `num_layers == 0` (Bypass Mode):**
* Implement **Masked Mean Pooling**.
* Input: `context_items` (B, S, D), `padding_mask` (B, S) (True=Padding).
* Logic:
* Invert mask: `mask = ~padding_mask` (Float: 1.0 for valid, 0.0 for pad).
* Expand mask: `mask = mask.unsqueeze(-1)` (B, S, 1).
* Sum: `sum_embeddings = torch.sum(context_items * mask, dim=1)`.
* Count: `sum_counts = torch.sum(mask, dim=1).clamp(min=1e-9)`.
* Result: `context_vec = sum_embeddings / sum_counts`.


* *Note:* Do **not** use `CLS` token or `PosEncoding` in this mode.


2. **Ensure Input Scaling is Preserved:**
* Ensure the `input_scale` logic (implemented in the previous step inside `score()`) remains active. This is crucial for amplifying the signal.



**Task 2: Update `train.py` Configuration**

1. **Simplify Model:**
* Set `num_layers` to **0**.
* *Reason:* This activates the Mean Pooling bypass.




**Outcome:**
This reduces the model to a "Neural Scorer" (Feature Engineering + MLP). It removes the optimization difficulty of the Transformer. The loss should drop to near zero.

---