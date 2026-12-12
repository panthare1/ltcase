"""
Evaluate a causal language model on Lithuanian case minimal pairs.

Two scores per pair:
  1. Sentence score: is log P(correct sentence) > log P(wrong sentence)?
  2. First-difference score: given the shared prefix, does the model give the
     correct form's first differing token a higher log-probability than the
     wrong form's? (This is the number activation patching will later track.)

Works with any CSV that has `sentence_good` and `sentence_bad` columns, e.g.
  - lt_case_minimal_pairs.csv   (our 160 template pairs; group by `phenomenon`)
  - jak_pairs_annotated.csv     (305 pairs; group by `case` or `category`)

Usage:
  python eval_pairs.py --model google/gemma-3-1b-pt \
      --pairs lt_case_minimal_pairs.csv --group-col phenomenon \
      --out results/baseline_templates.csv
"""
import argparse
import collections
import csv
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def sentence_logprobs(model, tok, texts, device, batch_size):
    """Sum of token log-probs for each text (BOS added by the tokenizer)."""
    scores = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            logits = model(**enc).logits.float()
        logp = torch.log_softmax(logits[:, :-1], dim=-1)
        target = enc.input_ids[:, 1:]
        mask = enc.attention_mask[:, 1:].float()
        tok_lp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1) * mask
        scores += tok_lp.sum(-1).tolist()
    return scores


def first_diff_score(model, tok, good, bad, device):
    """Log-prob difference at the first token where the two sentences differ."""
    g = tok(good, return_tensors="pt").input_ids[0]
    b = tok(bad, return_tensors="pt").input_ids[0]
    k = 0
    while k < min(len(g), len(b)) and g[k] == b[k]:
        k += 1
    if k == 0 or k >= min(len(g), len(b)):
        return None, k, None, None
    prefix = g[:k].unsqueeze(0).to(device)
    with torch.no_grad():
        logp = torch.log_softmax(model(prefix).logits[0, -1].float(), dim=-1)
    diff = (logp[g[k]] - logp[b[k]]).item()
    return diff, k, tok.decode(g[k]), tok.decode(b[k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id or local snapshot folder")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--group-col", default=None, help="column to report accuracy by")
    ap.add_argument("--drop-category", nargs="*", default=["exclude_ambiguous"],
                    help="skip rows whose `category` column has these values")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=getattr(torch, args.dtype)).to(device).eval()

    with open(args.pairs, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if "category" in rows[0]:
        rows = [r for r in rows if r["category"] not in set(args.drop_category)]
    print(f"{len(rows)} pairs from {args.pairs}")

    good = [r["sentence_good"].strip() for r in rows]
    bad = [r["sentence_bad"].strip() for r in rows]
    lp_good = sentence_logprobs(model, tok, good, device, args.batch_size)
    lp_bad = sentence_logprobs(model, tok, bad, device, args.batch_size)

    out_rows = []
    for r, g, b, lg, lb in zip(rows, good, bad, lp_good, lp_bad):
        diff, k, tg, tb = first_diff_score(model, tok, g, b, device)
        out_rows.append({**r,
                         "lp_good": round(lg, 4), "lp_bad": round(lb, 4),
                         "sentence_correct": int(lg > lb),
                         "first_diff_pos": k, "first_diff_good_tok": tg,
                         "first_diff_bad_tok": tb,
                         "first_diff_logit_diff": None if diff is None else round(diff, 4),
                         "first_diff_correct": None if diff is None else int(diff > 0)})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    def acc(rs, key):
        vals = [r[key] for r in rs if r[key] is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    summary = {"model": args.model, "pairs": args.pairs, "n": len(out_rows),
               "sentence_acc": acc(out_rows, "sentence_correct"),
               "first_diff_acc": acc(out_rows, "first_diff_correct"), "by_group": {}}
    if args.group_col:
        groups = collections.defaultdict(list)
        for r in out_rows:
            groups[r[args.group_col]].append(r)
        for gname, rs in sorted(groups.items()):
            summary["by_group"][gname] = {"n": len(rs),
                                          "sentence_acc": acc(rs, "sentence_correct"),
                                          "first_diff_acc": acc(rs, "first_diff_correct")}
    with open(os.path.splitext(args.out)[0] + "_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nOverall: sentence acc {summary['sentence_acc']}, "
          f"first-diff acc {summary['first_diff_acc']}")
    for gname, s in summary["by_group"].items():
        print(f"  {gname:40s} n={s['n']:3d}  sentence={s['sentence_acc']}  first-diff={s['first_diff_acc']}")


if __name__ == "__main__":
    main()
