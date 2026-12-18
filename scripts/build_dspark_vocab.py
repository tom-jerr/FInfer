"""Rank proposal IDs from assistant messages in JSONL, excluding held-out sessions."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Target tokenizer directory")
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--size", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--holdout", type=int, default=0, help="Skip first N shuffled sessions")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    if not 1 <= args.size <= tok.get_vocab_size():
        parser.error("size must be within the tokenizer vocabulary")
    lines = [line for line in args.data_file.read_text().splitlines() if line.strip()]
    if not 0 <= args.holdout < len(lines):
        parser.error("holdout must leave at least one calibration session")
    random.Random(args.seed).shuffle(lines)
    counts = Counter()
    for line in lines[args.holdout:]:
        for message in json.loads(line)["messages"]:
            if message["role"] == "assistant" and message.get("content"):
                counts.update(tok.encode(message["content"], add_special_tokens=False).ids)
    if not counts:
        parser.error("no assistant text in calibration data")
    # Keep control tokens and fill spare capacity with low-rank BPE entries.
    ranked = sorted(tok.get_added_tokens_decoder())
    ranked.extend(token for token, _ in counts.most_common())
    ranked.extend(range(args.size))
    ids = sorted(list(dict.fromkeys(ranked))[:args.size])
    args.out.write_text(json.dumps(ids) + "\n")
    print(f"{len(lines) - args.holdout} sessions, {len(counts)} observed IDs, {len(ids)} proposal IDs")


if __name__ == "__main__":
    main()
