# Lithuanian case in Gemma 3 1B: before and after Lithuanian training

Files:
- `eval_pairs.py` – accuracy on minimal pairs (sentence score + first-difference score)
- `prepare_data.py` – downloads and tokenizes Lithuanian text (FineWeb-2, `lit_Latn`)
- `train.py` – full continual pretraining with checkpoints, resume and weight snapshots
- `lt_case_minimal_pairs.csv` – our 160 template pairs
- `jak_pairs_annotated.csv` – the 305 Jakubauskaitė & Alhama pairs (**private: never push to a public repo**)

## Step 0 – once, before the lab (15 min)
1. Hugging Face account → open `google/gemma-3-1b-pt` → accept the Gemma license.
2. Settings → Access Tokens → new token with **Write** permission (needed for private snapshot uploads).

## Step 1 – set up the lab (10 min)
Shut down all other kernels (the course servers use the GPU), then in a terminal:
```bash
nvidia-smi                      # check A100 and free memory
pip install "transformers==4.57.1" "datasets==4.4.1" "accelerate==1.11.0" "huggingface_hub==0.36.0" \
    "tokenizers==0.22.1" "safetensors==0.6.2" "pyarrow==22.0.0"
hf auth login                   # paste your token (the lab already has these versions)
mkdir -p ~/ltcase && cd ~/ltcase   # upload the files here
```

## Step 2 – baseline on the original model (~5 min) — DO THIS FIRST
```bash
python eval_pairs.py --model google/gemma-3-1b-pt --pairs lt_case_minimal_pairs.csv \
    --group-col phenomenon --out results/base_templates.csv
python eval_pairs.py --model google/gemma-3-1b-pt --pairs jak_pairs_annotated.csv \
    --group-col case --out results/base_jak.csv
```
Check: if the original model is near 50% (chance) everywhere, the 1B model may be too weak
in Lithuanian — tell your supervisor and consider Gemma 3 4B.

## Step 3 – pilot run to test the pipeline (~20 min)
```bash
python prepare_data.py --tokens 5_000_000 --out data_pilot
python train.py --data data_pilot --out runs/pilot --snapshot-every 0.5
python eval_pairs.py --model runs/pilot/snapshots/<last snapshot> \
    --pairs lt_case_minimal_pairs.csv --group-col phenomenon --out results/pilot_templates.csv
```
Check: training loss goes down, no out-of-memory errors, snapshots appear in `runs/pilot/snapshots/`.
If memory runs out: `--batch-size 1 --grad-accum 64`, or `--optim adamw_bnb_8bit` (pip install bitsandbytes).

## Step 4 – main run (~200M tokens; roughly 3–6 h on an A100)
```bash
python prepare_data.py --tokens 200_000_000 --out data_200m
python train.py --data data_200m --out runs/lt_200m --hub-repo YOUR_HF_NAME/gemma3-1b-lt-200m
```
- If the session ends, run the **same command again**: it resumes from the last checkpoint.
- Snapshots (0%, 10%, … 100%) upload to your **private** HF repo, so they survive lab resets.
- `eval_loss` in the log: perplexity = exp(eval_loss). It should fall during training.

## Step 5 – evaluate every snapshot
```bash
for s in runs/lt_200m/snapshots/*; do
  python eval_pairs.py --model $s --pairs lt_case_minimal_pairs.csv --group-col phenomenon \
      --out results/$(basename $s)_templates.csv
done
```
Download the `results/` folder after every session.

## What "it worked" means
1. Lithuanian perplexity (exp(eval_loss)) clearly lower than at step 0.
2. Accuracy on the case pairs higher than the baseline, including the control pairs.
Only then start probing and activation patching on the original vs. final snapshot.
