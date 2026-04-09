"""Train a BPE tokenizer on catalyst structure data.

Usage:
    python -m catalyst.tokenizer.train_tokenizer \
        --src data/processed/train.parquet \
        --dst data/tokenizer \
        --vocab-size 1024
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from catalyst.data.serializer import SPECIAL_TOKENS

logger = logging.getLogger(__name__)

# Ordered list of special tokens — indices 0..3
SPECIAL_TOKEN_LIST = [
    SPECIAL_TOKENS["bos"],   # 0
    SPECIAL_TOKENS["cond"],  # 1
    SPECIAL_TOKENS["sep"],   # 2
    SPECIAL_TOKENS["eos"],   # 3
]


def train_tokenizer(
    texts: list[str],
    vocab_size: int = 1024,
    tokenizer_type: str = "bpe",
    digit_grouping: str = "single",
) -> Tokenizer:
    """Train a tokenizer on catalyst structure data.

    Args:
        tokenizer_type: "bpe" (default) or "wordlevel".
            BPE: character-level BPE learning domain-specific merges.
            WordLevel: digit/symbol-level tokenizer (like CatGPT).
        digit_grouping: "single" (each digit = 1 token) or "pair"
            (2-digit chunks, ~40% fewer coordinate tokens).
            Only applies to wordlevel tokenizer.

    Special tokens (<|bos|>, <|cond|>, <|sep|>, <|eos|>) are reserved at
    indices 0-3 and never split.
    """
    if tokenizer_type == "bpe":
        tokenizer = Tokenizer(models.BPE())
        tokenizer.decoder = decoders.Fuse()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=SPECIAL_TOKEN_LIST,
            show_progress=True,
            min_frequency=2,
        )
    elif tokenizer_type == "wordlevel":
        tokenizer = Tokenizer(models.WordLevel(unk_token="[UNK]"))
        # Register special tokens so they're matched BEFORE pre-tokenization.
        # This prevents <|bos|><|cond|> from merging into one token.
        from tokenizers import AddedToken
        tokenizer.add_special_tokens([
            AddedToken(st, special=True) for st in SPECIAL_TOKEN_LIST
        ])
        tokenizer.normalizer = normalizers.Sequence([
            # Add spaces around "=" sign so it becomes a separate token
            normalizers.Replace(Regex(r'='), ' = '),
            # Add space before uppercase letters that follow lowercase/digit chars
            # This splits compound formulas: "CuPt2" → "Cu Pt2", "HO" → "H O"
            # But preserves: "Pt" (no split, t is lowercase after P)
            normalizers.Replace(Regex(r'(?<=[A-Za-z0-9])(?=[A-Z])'), ' '),
        ])
        if digit_grouping == "pair":
            # Pair mode: "10.5985" → "10", ".", "59", "85" (~40% fewer tokens)
            digit_steps = [
                pre_tokenizers.Digits(individual_digits=False),
                pre_tokenizers.Split(Regex(r'\d{2}|\d'), behavior='isolated'),
            ]
        else:
            # Single mode: "10.5985" → "1","0",".","5","9","8","5"
            digit_steps = [
                pre_tokenizers.Digits(individual_digits=True),
            ]
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
            # Step 1: Isolate newlines as their own tokens
            pre_tokenizers.Split('\n', behavior='isolated'),
            # Step 2: Split on spaces (spaces are delimiters, removed)
            pre_tokenizers.Split(' ', behavior='removed'),
            # Step 3: Digit decomposition
            *digit_steps,
        ])
        tokenizer.decoder = decoders.Fuse()
        trainer = trainers.WordLevelTrainer(
            vocab_size=vocab_size,
            special_tokens=SPECIAL_TOKEN_LIST + ["[UNK]"],
            show_progress=True,
            min_frequency=1,
        )
    else:
        raise ValueError(
            f"Unknown tokenizer_type '{tokenizer_type}', expected 'bpe' or 'wordlevel'"
        )

    tokenizer.train_from_iterator(texts, trainer=trainer)

    return tokenizer


def analyze_tokenizer(
    tokenizer: Tokenizer,
    texts: list[str],
    n_sample: int = 10000,
) -> dict:
    """Compute token length statistics on a sample of texts."""
    sample = texts[:n_sample]
    token_lengths = []
    for text in sample:
        encoded = tokenizer.encode(text)
        token_lengths.append(len(encoded.ids))

    token_lengths = np.array(token_lengths)
    char_lengths = np.array([len(t) for t in sample])
    ratio = char_lengths / np.maximum(token_lengths, 1)

    stats = {
        "vocab_size": tokenizer.get_vocab_size(),
        "n_sampled": len(sample),
        "chars_per_token": {
            "mean": float(ratio.mean()),
            "median": float(np.median(ratio)),
        },
        "token_length": {
            "mean": float(token_lengths.mean()),
            "std": float(token_lengths.std()),
            "min": int(token_lengths.min()),
            "max": int(token_lengths.max()),
            "p50": float(np.percentile(token_lengths, 50)),
            "p95": float(np.percentile(token_lengths, 95)),
            "p99": float(np.percentile(token_lengths, 99)),
        },
    }

    # Coverage at candidate seq_lens
    coverage = {}
    for sl in [512, 768, 1024, 1536, 2048, 3072, 4096]:
        pct = float(100 * np.mean(token_lengths <= sl))
        coverage[str(sl)] = round(pct, 2)
    stats["coverage_by_seq_len"] = coverage

    return stats


def run(
    src: Path,
    dst: Path,
    vocab_size: int = 1024,
    tokenizer_type: str = "bpe",
    max_texts: int | None = None,
    digit_grouping: str = "single",
) -> None:
    """Full pipeline: load parquet → train tokenizer → save + analyze."""
    dst.mkdir(parents=True, exist_ok=True)

    # Load training texts
    logger.info("Loading texts from %s ...", src)
    table = pq.read_table(src, columns=["text"])
    texts = [row.as_py() for row in table["text"]]
    logger.info("Loaded %d texts", len(texts))

    # Subsample for training (full dataset not needed for tokenizer)
    if max_texts is not None and max_texts < len(texts):
        rng = np.random.default_rng(42)
        indices = rng.choice(len(texts), size=max_texts, replace=False)
        texts = [texts[i] for i in indices]
        logger.info("Subsampled to %d texts for training", len(texts))

    # Train
    logger.info(
        "Training %s tokenizer (vocab_size=%d) ...", tokenizer_type.upper(), vocab_size
    )
    tokenizer = train_tokenizer(
        texts, vocab_size=vocab_size, tokenizer_type=tokenizer_type,
        digit_grouping=digit_grouping,
    )
    logger.info("Vocab size: %d", tokenizer.get_vocab_size())

    # Save tokenizer
    tok_path = dst / "tokenizer.json"
    tokenizer.save(str(tok_path))
    logger.info("Saved tokenizer to %s", tok_path)

    # Verify special tokens
    for st in SPECIAL_TOKEN_LIST:
        tid = tokenizer.token_to_id(st)
        logger.info("  %s → id %d", st, tid)

    # Analyze
    logger.info("Analyzing token lengths ...")
    stats = analyze_tokenizer(tokenizer, texts)

    stats_path = dst / "tokenizer_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    logger.info("Saved stats to %s", stats_path)

    # Print summary
    tl = stats["token_length"]
    cpt = stats["chars_per_token"]
    print("\n=== Tokenizer Summary ===")
    print(f"  Vocab size:      {stats['vocab_size']}")
    print(f"  Chars/token:     {cpt['mean']:.2f} (mean), {cpt['median']:.2f} (median)")
    print(f"  Token lengths:   mean={tl['mean']:.0f}, P95={tl['p95']:.0f}, P99={tl['p99']:.0f}, max={tl['max']}")
    print("\n  Coverage by seq_len:")
    for sl, pct in stats["coverage_by_seq_len"].items():
        print(f"    {sl:>5s} tokens → {pct:.1f}%")

    # Roundtrip test
    sample = texts[0]
    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded.ids)
    # For WordLevel, the decoder may not perfectly reconstruct due to
    # normalizer changes (= → ' = ', uppercase splits). Compare decoded output.
    print("\n  Roundtrip test:")
    print(f"    Original length: {len(sample)}")
    print(f"    Decoded length:  {len(decoded)}")
    print(f"    First 200 chars original: {repr(sample[:200])}")
    print(f"    First 200 chars decoded:  {repr(decoded[:200])}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train BPE tokenizer on catalyst structure data."
    )
    parser.add_argument(
        "--src",
        type=Path,
        required=True,
        help="Path to train.parquet",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        required=True,
        help="Output directory for tokenizer files",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=1024,
        help="Vocab size (default: 1024)",
    )
    parser.add_argument(
        "--tokenizer-type",
        type=str,
        choices=["bpe", "wordlevel"],
        default="bpe",
        help="Tokenizer type: 'bpe' (default) or 'wordlevel'",
    )
    parser.add_argument(
        "--max-texts",
        type=int,
        default=None,
        help="Max texts to use for training (subsample if dataset is large)",
    )
    parser.add_argument(
        "--digit-grouping",
        type=str,
        choices=["single", "pair"],
        default="single",
        help="Digit grouping: 'single' (1 digit/token) or 'pair' (2 digits/token)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    run(
        src=args.src,
        dst=args.dst,
        vocab_size=args.vocab_size,
        tokenizer_type=args.tokenizer_type,
        max_texts=args.max_texts,
        digit_grouping=args.digit_grouping,
    )


if __name__ == "__main__":
    main()
