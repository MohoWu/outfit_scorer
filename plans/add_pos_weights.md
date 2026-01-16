
**Objective:** Fix the "Gradient Dilution" and stability issues by refactoring `compute_batch_loss` in `outfit_compatibility.py`.

**Implementation Steps:**

1. **Remove Old Weights:** Delete any code manually constructing a `loss_weights` matrix (element-wise weights).
2. **Define `pos_weight`:**
* Calculate the batch size `N = logits.shape[0]`.
* Create the weight tensor: `pos_weight = torch.tensor([float(N)], device=logits.device)`.
* *Reasoning:* This tells the loss function that every positive example is worth  N negative examples, balancing the class distribution.


3. **Compute Loss with 'Sum' Reduction:**
* Call the loss function:
```python
bce_loss = F.binary_cross_entropy_with_logits(
    logits,
    targets,
    pos_weight=pos_weight,
    reduction='sum'  # crucial: do not average yet
)

```




4. **Manually Normalize:**
* Instead of dividing by the total number of cells (which is huge), divide by the number of positive targets to keep gradients strong.
* `num_positives = targets.sum()`
* `final_loss = bce_loss / (num_positives + 1e-6)`


5. **Return:** `final_loss`.

---