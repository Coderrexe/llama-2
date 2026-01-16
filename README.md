## Llama 2-style Transformer implementation in PyTorch

This repository contains a minimal PyTorch implementation of a Llama 2-style Transformer decoder (RMSNorm, RoPE rotary embeddings, and KV-cached self-attention).

### Files

`model.py` implements the Transformer decoder stack (attention, feed-forward, RMSNorm, and the top-level Transformer module).

`helper.py` implements rotary positional embedding utilities (RoPE) and KV-head repetition for grouped-query attention.

`config.py` defines the `ModelArgs` configuration used to parameterize the model (dimensions, heads, layers, max sequence length, etc.).
