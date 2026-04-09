"""Pre-tokenize parquet text data and add segment_ids + loss_mask.

Converts text parquet → tokenized parquet with columns:
  - input_ids:   int32[seq_len]  (token IDs, padded)
  - segment_ids: int32[seq_len]  (0=cond, 1=struct, 2=pad)
  - loss_mask:   int32[seq_len]  (1=compute loss, 0=ignore)

Usage:
    python -m catalyst.model.prepare_data \
        --src data/processed/train.parquet \
        --dst data/tokenized/train.parquet \
        --tokenizer data/tokenizer/tokenizer.json \
        --seq-len 2048
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from catalyst.data.serializer import SPECIAL_TOKENS

logger = logging.getLogger(__name__)

SEP_TOKEN = SPECIAL_TOKENS["sep"]
EOS_TOKEN = SPECIAL_TOKENS["eos"]

# Segment IDs
SEG_COND = 0
SEG_STRUCT = 1
SEG_PAD = 2


def tokenize_sample(
    text: str,
    tokenizer: Tokenizer,
    seq_len: int,
    pad_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Tokenize a single sample and generate segment_ids + loss_mask.

    Returns (input_ids, segment_ids, loss_mask) or None if too long.
    """
    encoded = tokenizer.encode(text)
    ids = encoded.ids

    if len(ids) > seq_len:
        return None  # skip — no cropping

    # Find <|sep|> token position to split condition vs structure
    sep_id = tokenizer.token_to_id(SEP_TOKEN)

    sep_pos = None
    for i, tid in enumerate(ids):
        if tid == sep_id:
            sep_pos = i
            break

    n = len(ids)

    # Build segment_ids
    segment_ids = np.full(seq_len, SEG_PAD, dtype=np.int32)
    if sep_pos is not None:
        # Everything up to and including <|sep|> is condition
        segment_ids[:sep_pos + 1] = SEG_COND
        # Everything after <|sep|> is structure
        segment_ids[sep_pos + 1 : n] = SEG_STRUCT
    else:
        # No separator found — treat everything as structure
        segment_ids[:n] = SEG_STRUCT

    # Build loss_mask: only compute loss on structure tokens
    # Exclude <|sep|> itself, <|bos|>, <|cond|>, and padding
    loss_mask = np.zeros(seq_len, dtype=np.int32)
    if sep_pos is not None:
        loss_mask[sep_pos + 1 : n] = 1
    else:
        loss_mask[:n] = 1

    # Pad input_ids
    input_ids = np.full(seq_len, pad_id, dtype=np.int32)
    input_ids[:n] = ids

    return input_ids, segment_ids, loss_mask


def run(
    src: Path,
    dst: Path,
    tokenizer_path: Path,
    seq_len: int = 2048,
) -> None:
    """Tokenize all samples in a parquet file."""
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Accept either a directory (containing tokenizer.json) or the file directly
    if tokenizer_path.is_dir():
        tokenizer_path = tokenizer_path / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tokenizer.get_vocab_size()
    pad_id = 0  # use BOS token for padding (excluded from loss by loss_mask)

    logger.info("Loading %s ...", src)
    table = pq.read_table(src, columns=["text"])
    texts = [row.as_py() for row in table["text"]]
    logger.info("Loaded %d samples", len(texts))

    all_input_ids = []
    all_segment_ids = []
    all_loss_mask = []
    n_skipped = 0

    for i, text in enumerate(texts):
        result = tokenize_sample(text, tokenizer, seq_len, pad_id)
        if result is None:
            n_skipped += 1
            continue
        input_ids, segment_ids, loss_mask = result
        all_input_ids.append(input_ids.tolist())
        all_segment_ids.append(segment_ids.tolist())
        all_loss_mask.append(loss_mask.tolist())

        if (i + 1) % 50000 == 0:
            logger.info("  processed %d / %d", i + 1, len(texts))

    logger.info(
        "Tokenized %d samples (%d skipped, seq_len=%d)",
        len(all_input_ids), n_skipped, seq_len,
    )

    # Write tokenized parquet
    out_table = pa.table({
        "input_ids": all_input_ids,
        "segment_ids": all_segment_ids,
        "loss_mask": all_loss_mask,
    })
    pq.write_table(out_table, dst)
    logger.info("Wrote %s", dst)

    # Stats
    token_lengths = [
        sum(1 for x in ids if x != pad_id) for ids in all_input_ids
    ]
    token_lengths = np.array(token_lengths)
    loss_counts = [sum(m) for m in all_loss_mask]
    loss_counts = np.array(loss_counts)

    print("\n=== Tokenization Summary ===")
    print(f"  Samples:     {len(all_input_ids)} ({n_skipped} skipped)")
    print(f"  Seq len:     {seq_len}")
    print(f"  Vocab size:  {vocab_size} (pad_id={pad_id})")
    print(f"  Token len:   mean={token_lengths.mean():.0f}, "
          f"P95={np.percentile(token_lengths, 95):.0f}, "
          f"max={token_lengths.max()}")
    print(f"  Loss tokens: mean={loss_counts.mean():.0f}, "
          f"P95={np.percentile(loss_counts, 95):.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-tokenize parquet data for MaxText training."
    )
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=2048)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    run(
        src=args.src,
        dst=args.dst,
        tokenizer_path=args.tokenizer,
        seq_len=args.seq_len,
    )


if __name__ == "__main__":
    main()
