"""
Download every training snapshot from your private Hugging Face repo, test it on
both sets of case pairs, then delete it again (to save disk space).
At the end, writes one summary table: results/summary_by_step.csv

Usage:
  python eval_snapshots.py --repo walasacikus/gemma3-1b-lt-200m
"""
import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys

from huggingface_hub import HfApi, snapshot_download

PAIR_SETS = [("templates", "lt_case_minimal_pairs.csv", "phenomenon"),
             ("jak", "jak_pairs_annotated.csv", "case")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--tmp", default="snaps")
    args = ap.parse_args()
    os.makedirs(args.results, exist_ok=True)

    names = sorted({p.split("/")[0] for p in HfApi().list_repo_files(args.repo)
                    if p.startswith("snapshot-step")})
    print(f"Found {len(names)} snapshots: {names}")

    for name in names:
        todo = [s for s in PAIR_SETS
                if not os.path.exists(f"{args.results}/{name}_{s[0]}_summary.json")]
        if not todo:
            print(f"{name}: already done, skipping")
            continue
        print(f"\n=== {name}: downloading ===")
        snapshot_download(args.repo, allow_patterns=[f"{name}/*"], local_dir=args.tmp)
        path = os.path.join(args.tmp, name)
        for tag, pairs, group in todo:
            subprocess.run([sys.executable, "eval_pairs.py", "--model", path, "--pairs", pairs,
                            "--group-col", group, "--out", f"{args.results}/{name}_{tag}.csv"],
                           check=True)
        shutil.rmtree(path)

    rows = []
    for f in sorted(glob.glob(f"{args.results}/snapshot-step*_summary.json")):
        base = os.path.basename(f)
        step = int(base.split("snapshot-step")[1][:6])
        tag = "templates" if "_templates_" in base else "jak"
        s = json.load(open(f, encoding="utf-8"))
        rows.append({"step": step, "pairs": tag, "group": "ALL", "n": s["n"],
                     "sentence_acc": s["sentence_acc"], "first_diff_acc": s["first_diff_acc"]})
        for g, v in s["by_group"].items():
            rows.append({"step": step, "pairs": tag, "group": g, "n": v["n"],
                         "sentence_acc": v["sentence_acc"], "first_diff_acc": v["first_diff_acc"]})
    out = f"{args.results}/summary_by_step.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {out} ({len(rows)} rows)")

    shutil.make_archive("results_all", "zip", args.results)
    print("Wrote results_all.zip -> right-click it in the file panel and Download")


if __name__ == "__main__":
    main()
