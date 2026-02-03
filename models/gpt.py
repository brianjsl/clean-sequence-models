# This file contains a full implementation of a basic GPT-style decodeer only transformer 
# Features:
# - MultiheadAttention implementation with Flash Attention and KV Caching support
# - Positional Embeddings (Sinusodial, Fourier, RoPE)
# - Layer/RMS Norm and Attention Mask

import torch
import torch.nn as nn