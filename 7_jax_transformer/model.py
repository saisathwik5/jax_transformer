import jax
import jax.numpy as jnp
from flax import linen as nn

class CausalSelfAttention(nn.Module):
    num_heads: int
    head_dim: int

    @nn.compact
    def __call__(self, x, mask=None, deterministic=True):
        # x shape: (batch, seq_len, embed_dim)
        B, L, E = x.shape
        # Total hidden dimension
        inner_dim = self.num_heads * self.head_dim
        
        # Linear projections
        q = nn.Dense(features=inner_dim, use_bias=False)(x)
        k = nn.Dense(features=inner_dim, use_bias=False)(x)
        v = nn.Dense(features=inner_dim, use_bias=False)(x)
        
        # Reshape to (batch, seq_len, num_heads, head_dim)
        q = q.reshape(B, L, self.num_heads, self.head_dim)
        k = k.reshape(B, L, self.num_heads, self.head_dim)
        v = v.reshape(B, L, self.num_heads, self.head_dim)
        
        # Scaled dot-product attention
        # transposed for batched matmul: (batch, num_heads, seq_len, head_dim)
        q = jnp.transpose(q, (0, 2, 1, 3))
        k = jnp.transpose(k, (0, 2, 1, 3))
        v = jnp.transpose(v, (0, 2, 1, 3))
        
        # Attention scores
        scale = 1.0 / jnp.sqrt(self.head_dim)
        # (batch, num_heads, seq_len, seq_len)
        scores = jnp.matmul(q, jnp.transpose(k, (0, 1, 3, 2))) * scale
        
        # Causal mask (if max_len is not fixed, we use the current seq_len)
        causal_mask = jnp.tril(jnp.ones((L, L)))
        # Reshape to broadcast over batch and heads: (1, 1, L, L)
        causal_mask = causal_mask.reshape((1, 1, L, L))
        
        # Apply mask
        # -1e9 instead of -inf to avoid NaNs sometimes
        scores = jnp.where(causal_mask, scores, -1e9)
        
        # Additional padding mask if provided
        if mask is not None:
             # assume mask is (batch, seq_len)
             mask = mask.reshape((B, 1, 1, L))
             scores = jnp.where(mask, scores, -1e9)
        
        attn_weights = nn.softmax(scores, axis=-1)
        
        # Dropout ideally goes here
        if not deterministic:
             attn_weights = nn.Dropout(rate=0.1)(attn_weights, deterministic=False)
             
        # Multiply by values
        # (batch, num_heads, seq_len, head_dim)
        out = jnp.matmul(attn_weights, v)
        
        # Transpose and flatten
        out = jnp.transpose(out, (0, 2, 1, 3))
        out = out.reshape((B, L, inner_dim))
        
        # Output projection
        out = nn.Dense(features=E, use_bias=False)(out)
        
        if not deterministic:
              out = nn.Dropout(rate=0.1)(out, deterministic=False)
              
        return out

class MLP(nn.Module):
    hidden_dim: int
    out_dim: int
    
    @nn.compact
    def __call__(self, x, deterministic=True):
        x = nn.Dense(features=self.hidden_dim)(x)
        x = nn.gelu(x)
        x = nn.Dense(features=self.out_dim)(x)
        if not deterministic:
            x = nn.Dropout(rate=0.1)(x, deterministic=False)
        return x

class Block(nn.Module):
    num_heads: int
    head_dim: int
    mlp_hidden_dim: int
    
    @nn.compact
    def __call__(self, x, mask=None, deterministic=True):
        norm1 = nn.LayerNorm()(x)
        attn_out = CausalSelfAttention(
            num_heads=self.num_heads, 
            head_dim=self.head_dim
        )(norm1, mask=mask, deterministic=deterministic)
        x = x + attn_out
        
        norm2 = nn.LayerNorm()(x)
        mlp_out = MLP(
            hidden_dim=self.mlp_hidden_dim, 
            out_dim=x.shape[-1]
        )(norm2, deterministic=deterministic)
        x = x + mlp_out
        return x

class Transformer(nn.Module):
    vocab_size: int
    embed_dim: int
    num_heads: int
    head_dim: int
    num_layers: int
    mlp_hidden_dim: int
    max_seq_len: int
    
    @nn.compact
    def __call__(self, x, mask=None, deterministic=True):
        B, L = x.shape
        
        # Token embeddings
        token_emb = nn.Embed(num_embeddings=self.vocab_size, features=self.embed_dim)(x)
        
        # Positional embeddings (learned simply)
        position_ids = jnp.arange(L)[None, :]
        pos_emb = nn.Embed(num_embeddings=self.max_seq_len, features=self.embed_dim)(position_ids)
        
        # Broadcast pos_emb over batch dimension
        pos_emb = jnp.broadcast_to(pos_emb, (B, L, self.embed_dim))
        
        x = token_emb + pos_emb
        if not deterministic:
            x = nn.Dropout(rate=0.1)(x, deterministic=False)
            
        for _ in range(self.num_layers):
            x = Block(
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                mlp_hidden_dim=self.mlp_hidden_dim
            )(x, mask=mask, deterministic=deterministic)
            
        x = nn.LayerNorm()(x)
        
        # Language model head (un-tied weights for simplicity)
        logits = nn.Dense(features=self.vocab_size)(x)
        
        return logits
