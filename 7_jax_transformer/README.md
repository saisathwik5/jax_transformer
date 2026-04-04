# JAX / Flax Transformer

A simple from-scratch implementation of a Transformer (decoder-only language model) using JAX and Flax.

## Structure
- `data.py`: Provides dummy data or character level datasets (Tiny Shakespeare).
- `model.py`: Flax components (`nn.Module`) for Attention, MLP, and full Transformer.
- `train.py`: Training loop utilizing JAX transformations (`jax.jit`, `jax.grad`).

## Setup
```bash
pip install -r requirements.txt
```

## Running
```bash
python train.py
```
