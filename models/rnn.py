import torch
import torch.nn as nn
from typing import Callable, Optional

class RNN(nn.Module):
    def __init__(
        self, 
        input_dim: int, 
        hidden_dim: int,
        out_dim: int,
        n_layers: int, 
        bias: bool = True,
        activation_fn: Callable = torch.tanh, 
    ):
        """
        Simple Elman-style Multi-Layer RNN.
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.n_layers = n_layers
        self.activation_fn = activation_fn

        self.W_hx = nn.ModuleList([nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim, bias = bias) for i in range(n_layers)])
        self.W_hh = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias = bias) for i in range(n_layers)])
        self.W_yh = nn.Linear(hidden_dim, out_dim, bias)

    def forward(
        self, 
        x: torch.Tensor,
        h_x: Optional[torch.Tensor] = None, 
    ):
        """
        Inputs:
            x: (B, N, D_in) input
            h_x: (B, N_layers, D_hidden) initial hidden tensor
        """
        b, n, d_in = x.shape

        if h_x is None:
            h_x = torch.zeros(b, self.n_layers, self.hidden_dim).to(x.device)

        b, _, d_hidden = h_x.shape

        h_seq = torch.zeros(b, n, self.n_layers, self.hidden_dim).to(x.device)

        output = []

        for i in range(n):
            for layer in range(self.n_layers):
                h_t_1 = x[:, i] if layer == 0 else h_t.clone()
                h_prev = h_x[:, layer] if i == 0 else h_seq[:, i - 1, layer]
                h_t = self.activation_fn(self.W_hx[layer](h_t_1) + self.W_hh[layer](h_prev)) # (B, d_hidden)
                h_seq[:, i, layer] = h_t 
            output.append(self.W_yh(h_seq[:, i, -1])) # (B,d_hidden)
        
        output = torch.stack(output, dim = 1) # (B, N, d_hidden)
        return output
