#!/usr/bin/env python3
"""Split dataset into train/test sets (70-30, shuffled)."""

import json
import random
import argparse


def main():
    parser = argparse.ArgumentParser(description="Split dataset into train/test")
    parser.add_argument("--input", type=str, default="data/sample-1000-rows.json", help="Input JSON file")
    parser.add_argument("--train_output", type=str, default="data/train.json", help="Train output file")
    parser.add_argument("--test_output", type=str, default="data/test.json", help="Test output file")
    parser.add_argument("--train_ratio", type=float, default=0.7, help="Train ratio (default: 0.7)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # Load data
    with open(args.input, 'r') as f:
        data = json.load(f)

    print(f"Loaded {len(data)} samples from {args.input}")

    # Shuffle
    random.seed(args.seed)
    random.shuffle(data)

    # Split
    split_idx = int(len(data) * args.train_ratio)
    train_data = data[:split_idx]
    test_data = data[split_idx:]

    # Save
    with open(args.train_output, 'w') as f:
        json.dump(train_data, f, indent=2)

    with open(args.test_output, 'w') as f:
        json.dump(test_data, f, indent=2)

    print(f"Train: {len(train_data)} samples -> {args.train_output}")
    print(f"Test:  {len(test_data)} samples -> {args.test_output}")


if __name__ == "__main__":
    main()
