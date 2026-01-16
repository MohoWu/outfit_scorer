### **Prompt for Coding Agent**

**System Role:** You are a Senior Machine Learning Engineer specializing in Recommender Systems, PyTorch, and Metric Learning.

**Objective:** Implement a "Context-Aware Compatibility Re-ranker" for fashion outfits. The model scores how well a candidate item fits an existing partial outfit (the context).

**Input Data:** The model uses pre-computed embeddings (e.g., CLIP vectors, dim=512). It does not process raw images.

Note that the model training will be conducted on Google Colab using T4 GPUs, so ensure efficiency and compatibility.

---

### **1. Model Architecture Specs (`OutfitCompatibilityModel`)**

Please implement a PyTorch `nn.Module` with two main components:

1. **Context Encoder (Transformer):**
* **Input:** A batch of sequences `(Batch_Size, Seq_Len, Embed_Dim)`.
* Represents the existing items (e.g., Shirt, Pants).
* **Crucial:** Prepend a learnable `[CLS]` token to every sequence.


* **Architecture:** Use `nn.TransformerEncoder` (2-4 layers, 4-8 heads, batch_first=True).
* **Output:** Extract the embedding of the `[CLS]` token from the final layer. This is the **Context Vector ()**.


2. **Compatibility Scoring Head (MLP):**
* **Input:** Takes the **Context Vector ()** and a **Candidate Item Vector ()**.
* **Feature Engineering:** Combine them using `Concat(C * V, |C - V|)` (element-wise product and absolute difference).
* **Network:** A small MLP: `Linear -> ReLU -> Dropout -> Linear`.
* **Output:** A single logit (unnormalized score) per pair.



---

### **2. Training & Loss Logic (Advanced)**

Implement a custom loss function `compute_batch_loss` that maximizes the score of the **Positive Item** while minimizing the scores of **In-Batch Negatives** AND **Hard Negatives**, with support for masking.

**A. Inputs:**

* `context_embeddings`:  — Output from the Transformer.
* `pos_item_embeddings`:  — The correct item for each context.
* `hard_neg_embeddings`:  — A specifically chosen "wrong style" item for each context.
* `ignore_mask` (Optional):  — A binary mask where `1` indicates "ignore this pair" (e.g., for accidental matches in the batch).

**B. Step-by-Step Matrix Construction:**

1. **Positive & In-Batch Scores:** Compute the similarity scores (using the MLP head) between every `context[i]` and every `pos_item[j]`.
* Result: A matrix of shape .
* *Diagonal * = Positive Pairs (Targets).
* *Off-diagonal * = Random In-Batch Negatives.


2. **Hard Negative Scores:** Compute scores for the specific pair `context[i]` vs `hard_neg[i]`.
* Result: A column vector of shape .


3. **Concatenation:** Concatenate the Hard Negative column to the end of the  matrix.
* **Final Logits Shape:** .



**C. Masking Logic:**

* If `ignore_mask` is provided:
* Pad the mask to shape  (add a column of zeros to the end, as we never mask the Hard Negative).
* Wherever the mask is `1`, set the corresponding logit value to `-infinity`.
* This removes those specific "False Negatives" from the Softmax calculation so the model isn't penalized.



**D. Loss Calculation:**

* Apply **Cross Entropy Loss**.
* **Targets:** For every row , the correct class label is index .

---

### **3. Deliverables**

1. **Class Code:** The `OutfitCompatibilityModel` in PyTorch.
2. **Loss Function:** The `compute_batch_loss` function with the matrix concatenation and masking logic.
3. **Example Usage:** A `__main__` block with dummy tensors (`torch.randn`) showing a forward pass, the creation of a dummy mask, and the loss calculation to ensure shapes align.