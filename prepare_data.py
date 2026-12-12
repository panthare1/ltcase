"""
Download Lithuanian web text, tokenize it with the Gemma 3 tokenizer, and pack
it into flat token files for training.

Default source: FineWeb-2, Lithuanian subset (lit_Latn), streamed so nothing
huge is downloaded up front. Every 200th document goes to the validation file.

Usage (pilot, ~5M tokens, a few minutes):
  python prepare_data.py --tokens 5_000_000 --out data_pilot
Main run (~200M tokens):
  python prepare_data.py --tokens 200_000_000 --out data_200m

Output: <out>/train.bin, <out>/val.bin (uint32 token ids), <out>/meta.json
"""
import argparse
import json
import os

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="google/gemma-3-1b-pt")
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-2")
    ap.add_argument("--config", default="lit_Latn")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--tokens", type=int, default=200_000_000, help="target training tokens")
    ap.add_argument("--val-tokens", type=int, default=2_000_000)
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    eos = tok.eos_token_id
    ds = load_dataset(args.dataset, name=args.config, split="train", streaming=True)

    files = {"train": open(os.path.join(args.out, "train.bin"), "wb"),
             "val": open(os.path.join(args.out, "val.bin"), "wb")}
    counts = {"train": 0, "val": 0}
    docs = 0
    batch = []

    def flush(texts):
        enc = tok(texts, add_special_tokens=False)["input_ids"]
        for j, ids in enumerate(enc):
            split = "val" if (docs_start + j) % args.val_every == 0 and counts["val"] < args.val_tokens else "train"
            arr = np.asarray(ids + [eos], dtype=np.uint32)
            files[split].write(arr.tobytes())
            counts[split] += len(arr)

    docs_start = 0
    for ex in ds:
        text = (ex.get(args.text_col) or "").strip()
        if not text:
            continue
        batch.append(text)
        docs += 1
        if len(batch) == 1000:
            flush(batch)
            docs_start = docs
            batch = []
            print(f"\r{docs:,} docs  train {counts['train']:,} tok  val {counts['val']:,} tok", end="")
            if counts["train"] >= args.tokens:
                break
    if batch and counts["train"] < args.tokens:
        flush(batch)
    for f in files.values():
        f.close()

    meta = {"tokenizer": args.tokenizer, "dataset": args.dataset, "config": args.config,
            "docs": docs, "train_tokens": counts["train"], "val_tokens": counts["val"],
            "dtype": "uint32", "eos_id": eos, "bos_id": tok.bos_token_id}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("\n", json.dumps(meta, indent=2))


if __name__ == "__main__":
    import sys
    main()
    # The streaming download leaves background threads that can crash Python at
    # shutdown ("PyGILState_Release"). All files are already closed, so exit hard.
    sys.stdout.flush()
    os._exit(0)
