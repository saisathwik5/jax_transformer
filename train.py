import jax
import jax.numpy as jnp
import optax
import numpy as np
from data import get_dummy_data, CharTokenizer
from model import Transformer
import time

def create_train_state(rng, model, learning_rate, vocab_size, max_seq_len, embed_dim):
    """Initializes model parameters and optax state."""
    # dummy input
    dummy_x = jnp.ones((1, max_seq_len), dtype=jnp.int32)
    
    # Initialize parameters
    params = model.init(rng, dummy_x, deterministic=True)['params']
    
    # Initialize optimizer
    tx = optax.adamw(learning_rate, weight_decay=1e-4)
    opt_state = tx.init(params)
    
    return params, opt_state, tx

def cross_entropy_loss(logits, targets):
    """Computes cross entropy loss."""
    # logits shape: (batch, seq_len, vocab_size)
    # targets shape: (batch, seq_len)
    
    # One-hot encode targets
    num_classes = logits.shape[-1]
    targets_one_hot = jax.nn.one_hot(targets, num_classes)
    
    # log softmax
    log_preds = jax.nn.log_softmax(logits, axis=-1)
    
    # Compute loss
    loss = -jnp.sum(targets_one_hot * log_preds, axis=-1)
    return jnp.mean(loss)

def get_train_step(model, tx):
    """Returns a jitted training step function."""
    
    def loss_fn(params, x, targets, rng_dropout):
        logits = model.apply({'params': params}, x, deterministic=False, rngs={'dropout': rng_dropout})
        loss = cross_entropy_loss(logits, targets)
        return loss

    @jax.jit
    def train_step(state_params, state_opt, x, targets, rng):
        # Split PRNG key for dropout
        rng, dropout_rng = jax.random.split(rng)
        
        # Compute loss and gradients
        grad_fn = jax.value_and_grad(loss_fn)
        loss, grads = grad_fn(state_params, x, targets, dropout_rng)
        
        # Apply gradients
        updates, new_opt_state = tx.update(grads, state_opt, state_params)
        new_params = optax.apply_updates(state_params, updates)
        
        return new_params, new_opt_state, loss, rng
        
    return train_step

def generate(model, params, prompt_ids, max_new_tokens, max_seq_len, rng):
    """Autoregressive text generation."""
    
    @jax.jit
    def forward_step(p, x):
        return model.apply({'params': p}, x, deterministic=True)
    
    current_ids = prompt_ids
    
    for _ in range(max_new_tokens):
        # Crop context to max_seq_len
        context = current_ids[:, -max_seq_len:]
        seq_len = context.shape[1]
        
        # Pad context to max_seq_len to avoid recompilation
        pad_len = max_seq_len - seq_len
        if pad_len > 0:
            padded_context = jnp.pad(context, ((0, 0), (0, pad_len)), constant_values=0)
        else:
            padded_context = context

        # Forward pass
        logits = forward_step(params, padded_context)
        
        # Get logits for the last valid token
        next_token_logits = logits[:, seq_len - 1, :]
        
        # Simple greedy decoding (argmax)
        next_token = jnp.argmax(next_token_logits, axis=-1, keepdims=True)
        
        # Append to sequence
        current_ids = jnp.concatenate([current_ids, next_token], axis=1)
        
    return current_ids

def main():
    # Tokenizer for decoding later
    tokenizer = CharTokenizer()

    # Hyperparameters
    vocab_size = tokenizer.vocab_size
    max_seq_len = 32
    embed_dim = 64
    num_heads = 4
    head_dim = 16
    num_layers = 2
    mlp_hidden_dim = 128
    
    batch_size = 32
    learning_rate = 1e-3
    epochs = 10
    
    # Get reproducible PRNG Key
    rng = jax.random.PRNGKey(42)
    rng, init_rng = jax.random.split(rng)
    
    # Initialize model
    model = Transformer(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        num_heads=num_heads,
        head_dim=head_dim,
        num_layers=num_layers,
        mlp_hidden_dim=mlp_hidden_dim,
        max_seq_len=max_seq_len
    )
    
    print("Initializing model...")
    params, opt_state, tx = create_train_state(
        init_rng, model, learning_rate, vocab_size, max_seq_len, embed_dim
    )
    
    # Compile training step
    train_step = get_train_step(model, tx)
    
    print("Generating dataset...")
    # Get somewhat predictable dummy data
    batches = get_dummy_data(vocab_size, max_seq_len, batch_size, num_batches=200)
    
    print("Starting training...")
    for epoch in range(epochs):
        epoch_loss = 0.0
        start_t = time.time()
        for x, y in batches:
            # Convert to jax arrays
            x = jnp.array(x)
            y = jnp.array(y)
            
            # Step
            params, opt_state, loss, rng = train_step(params, opt_state, x, y, rng)
            epoch_loss += loss.item()
            
        elapsed = time.time() - start_t
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss/len(batches):.4f} - Time: {elapsed:.2f}s")
        
    # Generate text
    print("\n--- Generating Sequence ---")
    prompt = np.array([[tokenizer.encode('A')[0]]]) # Example prompt
    rng, gen_rng = jax.random.split(rng)
    
    gen_ids = generate(model, params, prompt, max_new_tokens=20, max_seq_len=max_seq_len, rng=gen_rng)
    # the model learns to output sequences like (x, x+1, x+2) on dummy data
    
    generated_text = tokenizer.decode(gen_ids[0].tolist())
    print(f"Generated pseudo-sequence (character indices mapped to vocab):")
    print(f"-> {generated_text}")

if __name__ == "__main__":
    main()
