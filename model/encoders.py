import torch
import torch.nn as nn

from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
 
class LatentsEncoder(nn.Module):
    """
    Stable latent->token encoder for Aurora latents.

    Input:  aurora_values of shape (B, 4, 4, 4, 4, 1024)
    Output: aurora_features of shape (B, 256, hidden_dim)
    """

    def __init__(
        self,
        hidden_dim: int,
    ):
        super().__init__()
        input_dim = 1024 # "The encoder assumes Aurora latents have last-dim 1024."

        self.hidden_dim = hidden_dim

        # Norm in latent space
        self.mm_soft_emb_norm_in = Gemma4RMSNorm(input_dim, with_scale=False)

        # Projection to model hidden size
        self.mm_input_projection = nn.Linear(input_dim, hidden_dim, bias=False)
        nn.init.xavier_uniform_(self.mm_input_projection.weight)

        # Norm in model hidden space
        self.mm_soft_emb_norm_out = Gemma4RMSNorm(hidden_dim, with_scale=False)

    def forward(self, aurora_values: torch.FloatTensor) -> torch.FloatTensor:
        B, T, L, H, W, C = aurora_values.shape  # (B, 4, 4, 4, 4, 1024)
        # Flatten exactly to 256 tokens
        x = aurora_values.reshape(B, T * L * H * W, C)  # (B, 256, 1024)

        # Latent-space normalization
        x = self.mm_soft_emb_norm_in(x)

        # Project to model hidden size
        x = self.mm_input_projection(x)

        # Hidden-space normalization
        x = self.mm_soft_emb_norm_out(x)

        return x.to(dtype=aurora_values.dtype)


class GriddedEncoder(nn.Module):
    def __init__(self, 
                hidden_dim: int
                ):
        super().__init__()
        # Single linear layer - processes everything at once
        self.input_dim = 1024 # "This encoder assumes gridded data has last-dim 1024."
        
        self.hidden_dim = hidden_dim

        # Norm in latent space
        self.mm_soft_emb_norm_in = Gemma4RMSNorm(self.input_dim, with_scale=False)

        # Projection to model hidden size
        self.mm_input_projection = nn.Linear(self.input_dim, self.hidden_dim, bias=False)
        nn.init.xavier_uniform_(self.mm_input_projection.weight)

        # Norm in model hidden space
        self.mm_soft_emb_norm_out = Gemma4RMSNorm(hidden_dim, with_scale=False)
        
    def forward(self, gridded_values: torch.FloatTensor):
        B, T, L, H, W = gridded_values.shape  # B, 4, 5, 16, 16
        x = gridded_values.permute(0, 2, 1, 3, 4).reshape(B, L, self.input_dim)  # (B, 5, 1024)
        
        # Latent-space normalization
        x = self.mm_soft_emb_norm_in(x)

        # Project to model hidden size
        x = self.mm_input_projection(x) 

        # Hidden-space normalization
        x = self.mm_soft_emb_norm_out(x)
        
        return x.to(dtype=gridded_values.dtype)