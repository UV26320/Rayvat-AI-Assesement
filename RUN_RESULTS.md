# Run Results

## Environment

- Python environment: `New_env`
- Device: CPU
- Framework: PyTorch 2.13.0+cpu
- Dataset: Project Gutenberg Shakespeare text
- Dataset URL: https://www.gutenberg.org/cache/epub/100/pg100.txt

## Training Configuration

- Token level: word
- Sequence length: 30
- Max training tokens: 60000
- Embedding dimension: 64
- LSTM hidden dimension: 128
- LSTM layers: 1
- Batch size: 128
- Max epochs: 8
- Early stopping patience: 3

## Training Summary

Training stopped early after epoch 6 because validation loss stopped improving.
The best checkpoint was saved after epoch 3.

Best validation loss:

- Epoch 3: `6.2755`

Output files:

- `outputs/best_lstm_model.pt`
- `outputs/config.json`
- `outputs/training_history.json`
- `outputs/vocab.json`
- `outputs/generated_samples.txt`

## Sample Output

Seed:

```text
to be or not to be
```

Generated:

```text
to be or not to be a common s house enter lafew and parolles parolles me messenger i know not you parolles you shall take this lord of this time s the greatest i can make me this ring and i will not think that you will never you sir he may be here that i am not in the other of the other of the man of the world s name to the man is of a man for you to this man will be
```

## Bonus Notes

Longer sequence length gives the model more context, but increases CPU training time. A deeper LSTM can model more complex language patterns, but on small CPU runs it may overfit faster. Word-level generation produces readable tokens quickly, while character-level generation needs more training to form coherent words.
