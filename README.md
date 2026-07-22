# LSTM Text Generation Assessment

This folder contains a CPU-only LSTM text generator for the Generative AI Engineer assessment. It uses a public-domain Shakespeare text dataset, preprocesses the text, trains an LSTM next-token model, and writes generated samples.

## Dataset

Default dataset:

https://www.gutenberg.org/cache/epub/100/pg100.txt

The script downloads it automatically when you run it. To use a manually downloaded `.txt` file instead, put it at `data/shakespeare.txt` or pass `--dataset_path path/to/file.txt --no_download`.

## Install

CPU-only PyTorch:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Or, if you already have a working Python environment:

```bash
pip install -r requirements.txt
```

## Run

From this folder:

```bash
python lstm_text_generation.py
```

Faster CPU smoke run:

```bash
python lstm_text_generation.py --epochs 3 --max_tokens 20000 --hidden_dim 128 --embedding_dim 64
```

Better quality CPU run:

```bash
python lstm_text_generation.py --epochs 10 --max_tokens 100000 --hidden_dim 256 --embedding_dim 128 --sequence_length 40
```

Character-level variant:

```bash
python lstm_text_generation.py --token_level char --sequence_length 80 --max_vocab_size 100 --epochs 8
```

Deeper LSTM bonus experiment:

```bash
python lstm_text_generation.py --lstm_layers 2 --dropout 0.3 --epochs 10 --max_tokens 100000
```

## Output Files

After training, the script creates:

- `outputs/best_lstm_model.pt` - best checkpoint by validation loss
- `outputs/config.json` - training configuration
- `outputs/vocab.json` - token-to-index and index-to-token vocabulary
- `outputs/training_history.json` - train/validation loss and accuracy per epoch
- `outputs/generated_samples.txt` - sample text generated from three seed inputs

## What The Code Covers

- Loads a public-domain `.txt` dataset.
- Lowercases text and removes punctuation.
- Tokenizes text into word or character sequences.
- Creates input-output pairs where the target is the next token.
- Builds an embedding + LSTM + dense output model in PyTorch.
- Uses cross entropy loss and Adam optimizer.
- Splits training and validation data.
- Saves the best checkpoint and uses early stopping.
- Generates readable text from seed inputs.
- Runs on CPU only.
