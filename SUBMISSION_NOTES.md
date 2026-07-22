# Submission Notes

## Project Summary

The solution trains a CPU-only LSTM text generation model on Shakespeare text from Project Gutenberg. The model learns next-token prediction from cleaned text sequences and then generates text by repeatedly sampling the next predicted token from a seed phrase.

## Architecture

- Embedding layer to convert token IDs into dense vectors.
- LSTM layer or stacked LSTM layers for sequence modeling.
- Fully connected output layer that predicts the next token.
- Softmax sampling is applied during generation through PyTorch probabilities.

## Preprocessing

- Convert text to lowercase.
- Remove punctuation and normalize whitespace.
- Tokenize at word level by default.
- Optionally tokenize at character level with `--token_level char`.
- Convert tokens to integer IDs using a capped vocabulary with `<unk>` for rare tokens.

## Training

- Training and validation split is controlled by `--val_split`.
- Loss function: cross entropy.
- Optimizer: Adam.
- Early stopping is controlled by `--patience`.
- Best model checkpoint is saved to `outputs/best_lstm_model.pt`.

## Text Generation

Seed text is cleaned with the same preprocessing pipeline, encoded into token IDs, and passed through the trained LSTM. The script samples the next token repeatedly using temperature and optional top-k sampling, then converts token IDs back to text.

## Bonus Experiment Ideas

Try these commands and compare `outputs/generated_samples.txt` plus validation loss:

```bash
python lstm_text_generation.py --sequence_length 20 --epochs 8
python lstm_text_generation.py --sequence_length 40 --epochs 8
python lstm_text_generation.py --lstm_layers 2 --dropout 0.3 --epochs 10
python lstm_text_generation.py --token_level char --sequence_length 80 --epochs 8
```

Expected behavior:

- Longer sequence lengths usually improve context but train more slowly.
- A deeper LSTM can model richer patterns but may overfit on small CPU runs.
- Character-level generation has a smaller vocabulary and fewer unknown tokens, but needs more training to form coherent words.
- Word-level generation produces more readable words sooner, but rare words become `<unk>` unless the vocabulary is increased.
