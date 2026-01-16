# Implementation Plan: Context-Aware Compatibility Re-ranker

## Overview
Implement `OutfitCompatibilityModel` - a PyTorch model that scores how well a candidate item fits an existing partial outfit using pre-computed embeddings (Marqo-FashionSiglip, dim=768).

## File Structure
```
/Users/haowu/Projects/outfit_scorer/
└── outfit_compatibility.py   # Single file with model, loss, and demo
```
*Single file for easy copy/paste into Colab notebook*

## Implementation Details

### 1. OutfitCompatibilityModel Class

**Class Parameters:**
- `embed_dim`: int = 768 (Marqo-FashionSiglip dimension)
- `num_heads`: int = 8 (transformer attention heads)
- `num_layers`: int = 3 (transformer encoder layers)
- `mlp_hidden`: int = 256 (MLP hidden dimension)
- `dropout`: float = 0.1
- `max_seq_len`: int = 10 (max context items for positional encoding)

**Components:**

#### A. Context Encoder (Transformer)
```python
# Learnable [CLS] token: nn.Parameter(torch.randn(1, 1, embed_dim))
# Learnable positional encoding: nn.Parameter(torch.randn(1, max_seq_len+1, embed_dim))
# TransformerEncoderLayer with batch_first=True
# TransformerEncoder with num_layers
```

**Forward flow:**
1. Input: `(B, S, D)` - batch of context item embeddings
2. Prepend [CLS] token → `(B, S+1, D)`
3. Add learnable positional encoding (sliced to S+1)
4. Pass through TransformerEncoder
5. Extract `[:, 0, :]` (CLS position) → Context Vector `(B, D)`

#### B. Compatibility Scoring Head (MLP)
```python
# Input dim: 2 * embed_dim (concat of element-wise product + abs diff)
# Linear(2*D, mlp_hidden) -> ReLU -> Dropout -> Linear(mlp_hidden, 1)
```

**Forward flow:**
1. Input: Context Vector `C (B, D)`, Candidate Vector `V (B, D)`
2. Compute `C * V` (element-wise product)
3. Compute `|C - V|` (absolute difference)
4. Concat → `(B, 2*D)`
5. MLP → `(B, 1)` logit

**Methods:**
- `encode_context(context_items)` → Context Vector
- `score(context_vec, candidate_vec)` → logit
- `forward(context_items, candidate_items)` → logit (convenience method)

---

### 2. compute_batch_loss Function

**Function Signature:**
```python
def compute_batch_loss(
    model: OutfitCompatibilityModel,
    context_embeddings: Tensor,  # (B, D) - from transformer
    pos_item_embeddings: Tensor,  # (B, D)
    hard_neg_embeddings: Tensor,  # (B, D)
    ignore_mask: Optional[Tensor] = None  # (B, B) binary
) -> Tensor:
```

**Step-by-step Logic:**

1. **Build In-Batch Score Matrix (B x B):**
   - For each context[i], score against all pos_items[j]
   - Use broadcasting: expand context to (B, B, D), expand pos_items to (B, B, D)
   - Call model.score() → (B, B) matrix
   - Diagonal = positive pairs, off-diagonal = in-batch negatives

2. **Compute Hard Negative Scores (B x 1):**
   - Score context[i] vs hard_neg[i] → (B, 1) column

3. **Concatenate:**
   - `logits = torch.cat([in_batch_scores, hard_neg_scores], dim=1)` → (B, B+1)

4. **Apply Masking (if provided):**
   - Pad mask: `torch.cat([ignore_mask, zeros(B,1)], dim=1)` → (B, B+1)
   - `logits[mask == 1] = float('-inf')`

5. **Cross Entropy Loss:**
   - Targets: `torch.arange(B)` (diagonal is correct class)
   - `F.cross_entropy(logits, targets)`

---

### 3. Example Usage (__main__ block)

```python
if __name__ == "__main__":
    # Config
    B, S, D = 8, 3, 768  # batch, seq_len, embed_dim (Marqo-FashionSiglip)

    # Create model
    model = OutfitCompatibilityModel(embed_dim=D)

    # Dummy data
    context_items = torch.randn(B, S, D)      # outfit context
    pos_items = torch.randn(B, D)              # correct items
    hard_negs = torch.randn(B, D)              # hard negatives

    # Forward pass
    context_vecs = model.encode_context(context_items)

    # Dummy mask (e.g., items 0 and 2 are same category)
    ignore_mask = torch.zeros(B, B)
    ignore_mask[0, 2] = 1
    ignore_mask[2, 0] = 1

    # Compute loss
    loss = compute_batch_loss(model, context_vecs, pos_items, hard_negs, ignore_mask)
    print(f"Loss: {loss.item():.4f}")
```

---

## Key Implementation Notes

1. **Efficiency for T4 GPU:**
   - Use `batch_first=True` in Transformer (better memory layout)
   - Moderate layer count (3 layers) for memory efficiency
   - Single forward pass for in-batch negatives via matrix ops

2. **Numerical Stability:**
   - Use `-inf` for masked logits (not large negative number)
   - Cross entropy handles softmax internally

3. **Tensor Shape Summary:**
   | Tensor | Shape |
   |--------|-------|
   | context_items | (B, S, D) |
   | context_vec | (B, D) |
   | in_batch_scores | (B, B) |
   | hard_neg_scores | (B, 1) |
   | final_logits | (B, B+1) |
   | targets | (B,) values 0 to B-1 |

---

## Verification Plan

1. **Shape Verification:** Run example and verify all tensor shapes match expected
2. **Gradient Flow:** Verify `loss.backward()` runs without error
3. **Mask Behavior:** Check that masked positions show `-inf` in logits
4. **Loss Sanity:** Initial random loss should be ~log(B+1) ≈ 2.2 for B=8
