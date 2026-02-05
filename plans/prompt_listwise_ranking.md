**Objective:** Implement **Listwise Hierarchical Ranking** with **Transformer Context** and **Failure Reasoning**.

**Context:**

1. **Inputs:** An outfit context (sequence of items) and a list of candidate items.
2. **Goal:** Rank the candidates for that specific context.
3. **Architecture:** A **Transformer** aggregates the context items into a single vector. A **Branched MLP** then scores each candidate against that context vector and predicts failure reasons for hard negatives.
4. **Loss:** A hierarchical ranking loss (Positive > Good Match > Random Negative > Hard Negative).

---

### **Task 1: Implement Efficient Data Pipeline (`train.py`)**

**1. Define Data Schema (Docstring/Comments)**

* `inventory.json`: A dictionary mapping item_id to a dict containing "embedding" (list of floats) and "category" (string).
* `relationships.json`: A list of training samples. Each sample is a dict with:
  * `context_ids`: List of item IDs currently in the outfit.
  * `positives`: List of item IDs (True Matches). Label 3.
  * `good_matches`: List of item IDs (Acceptable Matches). Label 2.
  * `hard_negatives`: List of item IDs (Explicit Rejects). Label 0.
  * `failure_targets`: List of failures for each hard_negative.
  * `target_category`: String (e.g., "bottom"). Used to sample random negatives.



**2. Implement `OutfitDataset**`

* **Initialization:** Load both JSON files. Convert all inventory embeddings into a Tensor dictionary for fast lookup. Build a `category_index` dictionary mapping each category to a list of all its item IDs.
* **`__getitem__(idx)` Logic:**
  * **Context Processing:** Look up the embeddings for all items in `context_ids`. Return them as a stacked tensor (Sequence Length by 768). **Do not average them.**
  * **Candidate Assembly:** Create a list of candidates and labels.
  * Add **Positives** (Label 3).
  * Add **Good Matches** (Label 2).
  * Add **Hard Negatives** (Label 0).
  * **Dynamic Negative Sampling (Label 1):** Calculate how many more candidates are needed to reach `MAX_K` (Max_K is determined by category with the most items). Randomly sample that many item IDs from the `category_index` matching the `target_category`. Ensure no duplicates.


  * **Hydration:** Look up embeddings for all selected candidates.
  * **Return:** `context_items` (Tensor), `candidate_items` (Tensor), `labels` (List/Tensor), `failure_targets` (Tensor, optional).



**3. Implement `collate_fn**`

* **Padding Candidates:** Pad the `candidate_items` list to `MAX_K`.
* **Padding Labels:** Pad `labels` with -1 (Ignore Index).
* **Output:** Return the padded batches.

---

### **Task 2: Update `OutfitCompatibilityModel` (`outfit_compatibility.py`)**

**1. `__init__` Method**

* **Transformer (Keep Existing):** Keep the `self.transformer`, `self.cls_token`, `self.pos_encoding` components.
* **Branched MLP (New):** Keep the existing shared backbone with two heads


**2. `forward_train` Method**

* **Inputs:** `context_items` (Batch, Seq_Len, Dim), `candidates` (Batch, K, Dim).
* **Step A (Context Encoding):** Pass `context_items` through the Transformer and CLS token logic to get a single `context_vector` (Batch, Dim).
* **Step B (Broadcasting):** Expand `context_vector` to shape (Batch, K, Dim) so it matches the candidates.
* **Step C (Feature Interaction):** Flatten the batch and candidate dimensions. Compute element-wise product, absolute difference, and dot product between the context and every candidate.
* **Step D (Backbone):** Pass features through `self.mlp_backbone`.
* **Step E (Heads):**
* Pass through `self.score_head` to get scores. Reshape to (Batch, K).
* Pass through `self.failure_classifier` to get logits. Reshape to (Batch, K, Num_Classes).


* **Return:** `scores`, `failure_logits`.

**3. `score` Method (Inference)**

* Accept `context_items` and `candidate_items`. Run the Transformer, Feature Interaction, Backbone, and Score Head. Do NOT run the Failure Classifier.
* `forward` method should also be used for inference

---

### **Task 3: Implement Masked Hierarchical Loss (`outfit_compatibility.py`)**

**1. Define `compute_listwise_loss**`

* **Inputs:** `scores`, `labels`, `failure_logits`, `failure_targets`.

**2. Ranking Constraints (Per Row)**

* Create boolean masks for each label type (3, 2, 1, 0).
* **Constraint A:** The minimum score of Positives (Label 3) must be greater than the maximum score of Good Matches (Label 2) plus a margin of 0.1.
* **Constraint B:** The minimum score of Good Matches (Label 2) must be greater than the maximum score of Random Negatives (Label 1) plus a margin of 0.3.
* *Fallback:* If there are no Good Matches, enforce Positive > Random + 0.4.


* **Constraint C:** The minimum score of Random Negatives (Label 1) must be greater than the maximum score of Hard Negatives (Label 0) plus a margin of 0.1.

**3. Auxiliary Loss (Failure Prediction)**

* Use `BCEWithLogitsLoss`.
* Apply the loss **only** to the candidates where the label is 0 (Hard Negatives), as these are the only ones with specific failure reasons.
* Scale this loss by a factor (e.g., 5.0) to ensure it impacts the gradients.

**4. Return**

* Sum of the ranking losses plus the weighted auxiliary loss.