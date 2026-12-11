"""
Full-parameter continual pretraining of Gemma 3 1B on Lithuanian text.

- All weights trained (no LoRA), fp32 master weights with bf16 autocast.
- Learning rate 2e-5, 5% warmup, cosine decay.
- Resumes automatically from the last checkpoint in --out (lab sessions end!).
- Keeps only the latest full checkpoint (with optimizer) for resuming, plus
  lightweight bf16 weight-only SNAPSHOTS at 0%, 10%, 20% ... 100% of training
  for the interpretability analysis.
- Optionally uploads each snapshot to a PRIVATE Hugging Face repo.

Usage (pilot):
  python train.py --data data_pilot --out runs/pilot --snapshot-every 0.5
Main run:
  python train.py --data data_200m --out runs/lt_200m --hub-repo YOUR_NAME/gemma3-1b-lt-200m
"""
import argparse
import json
import os

import numpy as np
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback,
                          TrainingArguments)
from transformers.trainer_utils import get_last_checkpoint


class PackedDataset(torch.utils.data.Dataset):
    """Fixed-length blocks from a flat uint32 token file, each starting with BOS."""

    def __init__(self, path, seq_len, bos_id, max_blocks=None):
        self.data = np.memmap(path, dtype=np.uint32, mode="r")
        self.body = seq_len - 1
        self.bos = bos_id
        self.n = len(self.data) // self.body
        if max_blocks:
            self.n = min(self.n, max_blocks)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        chunk = self.data[i * self.body:(i + 1) * self.body].astype(np.int64)
        ids = torch.from_numpy(np.concatenate([[self.bos], chunk]))
        return {"input_ids": ids, "labels": ids.clone()}


class SnapshotCallback(TrainerCallback):
    """Save bf16 weights at fixed fractions of training (and upload if asked)."""

    def __init__(self, every, out_dir, tok, hub_repo):
        self.every, self.out_dir, self.tok, self.hub_repo = every, out_dir, tok, hub_repo
        self.targets = set()

    def on_train_begin(self, args, state, control, **kw):
        k = round(1 / self.every)
        self.targets = {round(state.max_steps * i / k) for i in range(k + 1)}

    def _save(self, model, step):
        name = f"snapshot-step{step:06d}"
        path = os.path.join(self.out_dir, "snapshots", name)
        if os.path.exists(path):
            return
        sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
        model.save_pretrained(path, state_dict=sd, safe_serialization=True)
        self.tok.save_pretrained(path)
        print(f"\n[snapshot] saved {path}")
        if self.hub_repo:
            from huggingface_hub import HfApi
            api = HfApi()
            api.create_repo(self.hub_repo, private=True, exist_ok=True)
            api.upload_folder(folder_path=path, repo_id=self.hub_repo, path_in_repo=name)
            print(f"[snapshot] uploaded to {self.hub_repo}/{name}")

    def on_step_begin(self, args, state, control, model=None, **kw):
        if state.global_step == 0 and 0 in self.targets and state.is_world_process_zero:
            self._save(model, 0)

    def on_step_end(self, args, state, control, model=None, **kw):
        if state.global_step in self.targets and state.is_world_process_zero:
            self._save(model, state.global_step)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-3-1b-pt")
    ap.add_argument("--data", required=True, help="folder from prepare_data.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=2, help="per device")
    ap.add_argument("--grad-accum", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--save-steps", type=int, default=100,
                    help="full checkpoint every N steps (for resuming)")
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--snapshot-every", type=float, default=0.1)
    ap.add_argument("--hub-repo", default=None, help="private HF repo for snapshots")
    ap.add_argument("--attn", default="eager",
                    help="'eager' is the safe choice for Gemma training; try 'sdpa' for speed")
    ap.add_argument("--optim", default="adamw_torch_fused",
                    help="use 'adamw_bnb_8bit' if memory is tight (needs bitsandbytes)")
    args = ap.parse_args()

    with open(os.path.join(args.data, "meta.json")) as f:
        meta = json.load(f)
    tok = AutoTokenizer.from_pretrained(args.model)
    train_ds = PackedDataset(os.path.join(args.data, "train.bin"), args.seq_len, meta["bos_id"])
    val_ds = PackedDataset(os.path.join(args.data, "val.bin"), args.seq_len, meta["bos_id"],
                           max_blocks=200)
    tokens_per_step = args.seq_len * args.batch_size * args.grad_accum
    print(f"train blocks {len(train_ds):,} | val blocks {len(val_ds):,} | "
          f"{tokens_per_step:,} tokens/step | ~{len(train_ds) * args.seq_len // tokens_per_step:,} steps")

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32,
                                                 attn_implementation=args.attn)

    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=1,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup,
        lr_scheduler_type="cosine",
        weight_decay=0.1,
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        optim=args.optim,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=1,
        report_to="none",
        dataloader_num_workers=2,
        seed=0,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      callbacks=[SnapshotCallback(args.snapshot_every, args.out, tok, args.hub_repo)])

    last = get_last_checkpoint(args.out) if os.path.isdir(args.out) else None
    if last:
        print(f"Resuming from {last}")
    else:
        # Validation loss of the untouched model, so the end result has a baseline.
        print("[step 0]", trainer.evaluate())
    trainer.train(resume_from_checkpoint=last)
    print("[final]", trainer.evaluate())


if __name__ == "__main__":
    main()
