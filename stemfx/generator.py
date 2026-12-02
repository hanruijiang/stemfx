"""
Transformer-based FX chain generator.

Takes concatenated embeddings [emb_orig, emb_aug] and autoregressively
predicts FX chain token sequences with greedy decoding.
"""

import torch
import torch.nn as nn
import math
from typing import List, Optional


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, seq_len, d_model)
        Returns:
            x with positional encoding added
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class FXChainGenerator(nn.Module):
    """
    Transformer-based generator for FX chain prediction.

    Architecture:
        - Shared embedding projection: encoder_dim (512) → hidden_dim (512)
        - Applied to emb_orig and emb_aug separately → 1 token each → 2 memory tokens
        - Token embedding: vocab_size → 512
        - Positional encoding
        - Cross-attention memory (encoder embeddings as context)
        - Transformer decoder (6 layers, 8 heads)
        - Dual output heads:
            * Token head: 512 → vocab_size (categorical prediction)
            * Value head: (512 + 512) → 1 (parameter-aware, concat hidden + prev token embedding)
    """

    def __init__(
        self,
        vocab_size: int = 155,
        encoder_dim: int = 512,
        hidden_dim: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        feedforward_dim: int = 2048,
        dropout: float = 0.1,
        max_seq_len: int = 512,
        pad_token_idx: int = 0,
    ):
        """
        Initialize FX chain generator.

        Args:
            vocab_size: Size of token vocabulary
            encoder_dim: Dimension of BSFiLMEncoder output (512)
            hidden_dim: Hidden dimension of transformer
            num_layers: Number of transformer decoder layers
            num_heads: Number of attention heads
            feedforward_dim: Dimension of feedforward network
            dropout: Dropout probability
            max_seq_len: Maximum sequence length
            pad_token_idx: Index of PAD token
        """
        super().__init__()

        self.encoder_dim = encoder_dim

        # ===== Embedding Layers =====

        # Shared projection: encoder_dim (512) → hidden_dim (512)
        # Applied separately to emb_orig and emb_aug → 1 memory token each.
        # Total: 2 memory tokens (1 from original + 1 from augmented).
        # Weight sharing ensures both embeddings are projected into the same space.
        self.embedding_proj = nn.Sequential(
            nn.Linear(encoder_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Memory position embedding: distinguishes original (slot 0) from target (slot 1).
        # Without this, cross-attention is permutation-invariant over memory tokens,
        # making the decoder unable to tell which embedding is original vs augmented.
        self.memory_pos_embedding = nn.Parameter(torch.randn(2, hidden_dim) * 0.02)

        # Token embedding for input sequence
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=pad_token_idx)

        # Positional encoding
        self.pos_encoding = PositionalEncoding(hidden_dim, max_seq_len, dropout)

        # ===== Transformer Decoder =====

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation='relu',
            batch_first=True,
            norm_first=False
        )

        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers
        )

        # ===== Output Heads =====

        # Token head: Predict next token from vocabulary
        self.token_head = nn.Linear(hidden_dim, vocab_size)

        # Retained for strict compatibility with pretrained checkpoints.
        # Value head: Parameter-aware continuous value prediction in [0, 1]
        # Concatenates decoder hidden state with previous token's embedding (param name)
        # so the value head knows which parameter it's predicting for.
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize model weights."""
        # Initialize token embedding
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        if self.token_embedding.padding_idx is not None:
            with torch.no_grad():
                self.token_embedding.weight[self.token_embedding.padding_idx].fill_(0)

        # Initialize output heads
        nn.init.normal_(self.token_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.token_head.bias)

    @torch.no_grad()
    def generate(
        self,
        embedding_pairs: torch.Tensor,
        max_length: Optional[int] = None,
        bos_token_idx: int = 1,
        eos_token_idx: int = 2,
    ) -> List[int]:
        """Greedy token generation for one pair; max_length excludes BOS."""
        capacity = self.pos_encoding.pe.size(1)
        if max_length is None:
            max_length = min(512, capacity)
        if not isinstance(max_length, int) or not 1 <= max_length <= capacity:
            raise ValueError(f"max_length must be an integer between 1 and {capacity}")
        if embedding_pairs.shape != (1, 2 * self.encoder_dim):
            raise ValueError("Expected one pair of encoder embeddings")

        device = embedding_pairs.device
        emb_o = embedding_pairs[:, :self.encoder_dim]
        emb_a = embedding_pairs[:, self.encoder_dim:]
        memory = torch.cat(
            [self.embedding_proj(emb_o).unsqueeze(1),
             self.embedding_proj(emb_a).unsqueeze(1)], dim=1,
        )
        memory = memory + self.memory_pos_embedding.unsqueeze(0)

        tokens = [bos_token_idx]
        for _ in range(max_length):
            toks = torch.tensor([tokens], dtype=torch.long, device=device)
            tok_emb = self.pos_encoding(self.token_embedding(toks))
            mask = self._generate_square_subsequent_mask(toks.size(1)).to(device)
            dec_out = self.transformer_decoder(
                tgt=tok_emb, memory=memory, tgt_mask=mask
            )
            next_tok = int(self.token_head(dec_out[:, -1, :]).argmax(dim=-1).item())
            tokens.append(next_tok)
            if next_tok == eos_token_idx:
                break
        return tokens

    def _generate_square_subsequent_mask(self, size: int) -> torch.Tensor:
        """
        Generate causal mask for autoregressive generation.

        Args:
            size: Sequence length

        Returns:
            mask: (size, size) boolean mask (True = masked position)
        """
        mask = torch.triu(torch.ones(size, size), diagonal=1).bool()
        return mask
