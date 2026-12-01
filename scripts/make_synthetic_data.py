#!/usr/bin/env python3
"""Create a tiny synthetic NPZ with the PAMAP2-Hard-Context interface."""

import argparse
import json

import numpy as np


def split(rng, n, channels, seq_len, subjects):
    x = rng.normal(size=(n, seq_len, channels)).astype(np.float32)
    y = rng.integers(0, 12, size=n, dtype=np.int64)
    transition = rng.integers(0, 4, size=n, dtype=np.int64)
    return {
        "X": x,
        "y": y,
        "transition": transition,
        "y_seq": np.repeat(y[:, None], seq_len, axis=1),
        "subject": np.resize(np.asarray(subjects, dtype=np.int64), n),
        "activity_id": y + 1,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--channels", type=int, default=39)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    train = split(rng, 12, args.channels, args.seq_len, [101, 102])
    val = split(rng, 6, args.channels, args.seq_len, [106])
    test = split(rng, 6, args.channels, args.seq_len, [107, 109])
    payload = {}
    for name, item in (("train", train), ("val", val), ("test", test)):
        for key, value in item.items():
            payload["%s_%s" % (key, name)] = value
    payload["meta"] = np.array(
        json.dumps(
            {
                "dataset_name": "synthetic-interface-test",
                "input_dim": args.channels,
                "window_size": args.seq_len,
                "num_classes": 12,
                "sensor_feature_indices": {
                    "hand": list(range(0, 13)),
                    "chest": list(range(13, 26)),
                    "ankle": list(range(26, 39)),
                },
            }
        )
    )
    np.savez_compressed(args.output, **payload)
    print(args.output)


if __name__ == "__main__":
    main()
