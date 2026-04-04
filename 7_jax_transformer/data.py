import numpy as np

def get_dummy_data(vocab_size=65, seq_len=32, batch_size=8, num_batches=100):
    """
    Generate synthetic data for training the transformer.
    Returns a list of batches, where each batch is (inputs, targets).
    Inputs: shape (batch_size, seq_len)
    Targets: shape (batch_size, seq_len), which is Inputs shifted by 1.
    """
    # Create simple predictable data, e.g. repeated sequence
    batches = []
    for _ in range(num_batches):
        base = np.random.randint(0, vocab_size, size=(batch_size, 1))
        # Create sequences that increment
        seq = (base + np.arange(seq_len + 1)) % vocab_size
        
        inputs = seq[:, :-1]
        targets = seq[:, 1:]
        batches.append((inputs, targets))
    return batches

class CharTokenizer:
    """A very basic character-level tokenizer."""
    def __init__(self, text=""):
        # If no text provided, fallback to a small default set
        if not text:
            text = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \n.,!?'"
        chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, s: str):
        return [self.stoi.get(c, 0) for c in s]

    def decode(self, l: list):
        return ''.join([self.itos.get(i, '') for i in l])
