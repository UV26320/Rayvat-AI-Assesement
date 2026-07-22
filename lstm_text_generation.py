"""
CPU-only LSTM text generation assessment.

This script trains a word-level or character-level LSTM to predict the next
token in a public-domain text dataset, then generates text from seed prompts.

Default dataset:
Project Gutenberg - The Complete Works of William Shakespeare
https://www.gutenberg.org/cache/epub/100/pg100.txt

Example:
    python lstm_text_generation.py --epochs 8 --max_tokens 60000
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset, random_split
except ImportError as exc:
    raise SystemExit(
        "PyTorch is required. For CPU-only install, run:\n"
        "  pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
        "Then run this script again."
    ) from exc


DEFAULT_DATASET_URL = "https://www.gutenberg.org/cache/epub/100/pg100.txt"


@dataclass
class TrainConfig:
    token_level: str
    sequence_length: int
    embedding_dim: int
    hidden_dim: int
    lstm_layers: int
    dropout: float
    batch_size: int
    learning_rate: float
    epochs: int
    patience: int
    val_split: float
    max_vocab_size: int
    max_tokens: int
    seed: int


class SequenceDataset(Dataset):
    """Returns input token sequences and the next token as the target."""

    def __init__(self, token_ids: list[int], sequence_length: int) -> None:
        if len(token_ids) <= sequence_length:
            raise ValueError("Dataset is too small for the selected sequence length.")
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.sequence_length = sequence_length

    def __len__(self) -> int:
        return len(self.token_ids) - self.sequence_length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.token_ids[index : index + self.sequence_length]
        y = self.token_ids[index + self.sequence_length]
        return x, y


class LSTMTextGenerator(nn.Module):
    """Embedding + LSTM + dense output layer for next-token prediction."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        lstm_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            dropout=dropout if lstm_layers > 1 else 0.0,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        output, _ = self.lstm(embedded)
        last_output = output[:, -1, :]
        return self.fc(last_output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a CPU-only LSTM text generator and produce samples."
    )
    parser.add_argument("--dataset_path", type=Path, default=Path("data/shakespeare.txt"))
    parser.add_argument("--dataset_url", default=DEFAULT_DATASET_URL)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--token_level", choices=["word", "char"], default="word")
    parser.add_argument("--sequence_length", type=int, default=30)
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--lstm_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=0.002)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--val_split", type=float, default=0.1)
    parser.add_argument("--max_vocab_size", type=int, default=8000)
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=60000,
        help="Limit tokens for faster CPU training. Use 0 for the full dataset.",
    )
    parser.add_argument("--generate_tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sample_seed",
        action="append",
        default=[
            "to be or not to be",
            "the king and queen",
            "love is a smoke",
        ],
        help="Seed text for generation. Can be passed multiple times.",
    )
    parser.add_argument(
        "--no_download",
        action="store_true",
        help="Fail if dataset_path is missing instead of downloading it.",
    )
    return parser.parse_args()


def set_reproducibility(seed: int, threads: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, threads))


def download_dataset(url: str, path: Path, no_download: bool) -> None:
    if path.exists():
        return
    if no_download:
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place a .txt file there or remove --no_download."
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    print(f"Downloading dataset from {url}")
    with urllib.request.urlopen(request, timeout=60) as response:
        path.write_bytes(response.read())
    print(f"Saved dataset to {path}")


def strip_gutenberg_boilerplate(text: str) -> str:
    start_match = re.search(
        r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if start_match:
        text = text[start_match.end() :]

    end_match = re.search(
        r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if end_match:
        text = text[: end_match.start()]
    return text


def clean_text(text: str) -> str:
    """Lowercase text, remove punctuation, and normalize whitespace."""

    text = strip_gutenberg_boilerplate(text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str, token_level: str) -> list[str]:
    if token_level == "word":
        return text.split()
    if token_level == "char":
        return list(text)
    raise ValueError(f"Unsupported token level: {token_level}")


def build_vocabulary(
    tokens: list[str], max_vocab_size: int
) -> tuple[dict[str, int], list[str]]:
    counter = Counter(tokens)
    most_common = counter.most_common(max_vocab_size - 1)
    itos = ["<unk>"] + [token for token, _ in most_common]
    stoi = {token: index for index, token in enumerate(itos)}
    return stoi, itos


def encode_tokens(tokens: list[str], stoi: dict[str, int]) -> list[int]:
    unk_id = stoi["<unk>"]
    return [stoi.get(token, unk_id) for token in tokens]


def load_and_prepare_data(args: argparse.Namespace) -> tuple[list[int], dict[str, int], list[str], list[str]]:
    download_dataset(args.dataset_url, args.dataset_path, args.no_download)
    raw_text = args.dataset_path.read_text(encoding="utf-8", errors="ignore")
    cleaned = clean_text(raw_text)
    tokens = tokenize(cleaned, args.token_level)

    if args.max_tokens and args.max_tokens > 0:
        tokens = tokens[: args.max_tokens]

    if len(tokens) <= args.sequence_length + 1:
        raise ValueError("Not enough tokens after preprocessing. Use more data or a shorter sequence.")

    stoi, itos = build_vocabulary(tokens, args.max_vocab_size)
    token_ids = encode_tokens(tokens, stoi)
    return token_ids, stoi, itos, tokens


def make_loaders(
    token_ids: list[int],
    sequence_length: int,
    batch_size: int,
    val_split: float,
    seed: int,
) -> tuple[DataLoader, DataLoader]:
    dataset = SequenceDataset(token_ids, sequence_length)
    val_size = max(1, int(len(dataset) * val_split))
    train_size = len(dataset) - val_size
    if train_size < 1:
        raise ValueError("Training split is empty. Lower val_split or add more data.")

    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def run_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> tuple[float, float]:
    is_training = optimizer is not None
    model.train(is_training)

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for x, y in data_loader:
        x = x.to(device)
        y = y.to(device)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            logits = model(x)
            loss = criterion(logits, y)

            if is_training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total_examples += batch_size

    avg_loss = total_loss / total_examples
    accuracy = total_correct / total_examples
    return avg_loss, accuracy


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
    checkpoint_path: Path,
) -> list[dict[str, float]]:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    best_val_loss = math.inf
    patience_left = args.patience
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, None, device)
        elapsed = time.time() - start_time

        row = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "seconds": elapsed,
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} | "
            f"{elapsed:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_left = args.patience
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  Saved new best checkpoint to {checkpoint_path}")
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("Early stopping triggered.")
                break

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return history


def encode_seed(
    seed_text: str,
    token_level: str,
    stoi: dict[str, int],
    fallback_ids: list[int],
    sequence_length: int,
) -> tuple[list[str], list[int]]:
    cleaned = clean_text(seed_text)
    seed_tokens = tokenize(cleaned, token_level)
    if not seed_tokens:
        seed_tokens = ["the"] if token_level == "word" else ["t"]

    unk_id = stoi["<unk>"]
    seed_ids = [stoi.get(token, unk_id) for token in seed_tokens]

    if len(seed_ids) < sequence_length:
        prefix_len = sequence_length - len(seed_ids)
        prefix = fallback_ids[:prefix_len]
        seed_ids = prefix + seed_ids

    return seed_tokens, seed_ids[-sequence_length:]


def sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    unk_id: int,
) -> int:
    logits = logits.squeeze(0).clone()
    logits[unk_id] = -float("inf")
    logits = logits / max(temperature, 1e-6)

    if top_k > 0 and top_k < logits.numel():
        values, indices = torch.topk(logits, top_k)
        probs = torch.softmax(values, dim=0)
        sampled_position = torch.multinomial(probs, num_samples=1).item()
        return indices[sampled_position].item()

    probs = torch.softmax(logits, dim=0)
    return torch.multinomial(probs, num_samples=1).item()


def generate_text(
    model: nn.Module,
    seed_text: str,
    token_level: str,
    stoi: dict[str, int],
    itos: list[str],
    fallback_ids: list[int],
    sequence_length: int,
    generate_tokens: int,
    temperature: float,
    top_k: int,
    device: torch.device,
) -> str:
    model.eval()
    seed_tokens, context_ids = encode_seed(
        seed_text, token_level, stoi, fallback_ids, sequence_length
    )
    generated = list(seed_tokens)
    unk_id = stoi["<unk>"]

    with torch.no_grad():
        for _ in range(generate_tokens):
            x = torch.tensor([context_ids], dtype=torch.long, device=device)
            logits = model(x)
            next_id = sample_next_token(logits, temperature, top_k, unk_id)
            generated.append(itos[next_id])
            context_ids = context_ids[1:] + [next_id]

    if token_level == "char":
        return "".join(generated)
    return " ".join(generated).replace(" <unk>", "")


def save_metadata(
    output_dir: Path,
    config: TrainConfig,
    stoi: dict[str, int],
    itos: list[str],
    history: list[dict[str, float]],
    samples: list[dict[str, str]],
    dataset_url: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(
        json.dumps(asdict(config), indent=2), encoding="utf-8"
    )
    (output_dir / "vocab.json").write_text(
        json.dumps({"stoi": stoi, "itos": itos}, indent=2), encoding="utf-8"
    )
    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )

    lines = [
        "LSTM Text Generation Samples",
        "=" * 28,
        "",
        f"Dataset: {dataset_url}",
        f"Token level: {config.token_level}",
        f"Sequence length: {config.sequence_length}",
        f"Model: embedding={config.embedding_dim}, hidden={config.hidden_dim}, "
        f"layers={config.lstm_layers}",
        "",
    ]
    for index, sample in enumerate(samples, start=1):
        lines.append(f"Sample {index}")
        lines.append(f"Seed: {sample['seed']}")
        lines.append(f"Generated: {sample['generated']}")
        lines.append("")

    (output_dir / "generated_samples.txt").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_reproducibility(args.seed, args.threads)

    # The assignment requested CPU use. Keep this explicit even if CUDA exists.
    device = torch.device("cpu")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "best_lstm_model.pt"

    token_ids, stoi, itos, _tokens = load_and_prepare_data(args)
    train_loader, val_loader = make_loaders(
        token_ids,
        args.sequence_length,
        args.batch_size,
        args.val_split,
        args.seed,
    )

    model = LSTMTextGenerator(
        vocab_size=len(itos),
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        lstm_layers=args.lstm_layers,
        dropout=args.dropout,
    ).to(device)

    print(f"Using device: {device}")
    print(f"Vocabulary size: {len(itos)}")
    print(f"Training examples: {len(train_loader.dataset)}")
    print(f"Validation examples: {len(val_loader.dataset)}")

    history = train_model(model, train_loader, val_loader, args, device, checkpoint_path)

    samples = []
    for seed_text in args.sample_seed:
        generated = generate_text(
            model=model,
            seed_text=seed_text,
            token_level=args.token_level,
            stoi=stoi,
            itos=itos,
            fallback_ids=token_ids,
            sequence_length=args.sequence_length,
            generate_tokens=args.generate_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            device=device,
        )
        samples.append({"seed": seed_text, "generated": generated})
        print()
        print(f"Seed: {seed_text}")
        print(f"Generated: {generated}")

    config = TrainConfig(
        token_level=args.token_level,
        sequence_length=args.sequence_length,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        lstm_layers=args.lstm_layers,
        dropout=args.dropout,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        patience=args.patience,
        val_split=args.val_split,
        max_vocab_size=args.max_vocab_size,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )
    save_metadata(
        output_dir=args.output_dir,
        config=config,
        stoi=stoi,
        itos=itos,
        history=history,
        samples=samples,
        dataset_url=args.dataset_url,
    )
    print(f"\nSaved deliverables to {args.output_dir.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        raise SystemExit(130)
