# How to train ARDEN 1.0 [0.3B] on Debian with a 6 GB NVIDIA GPU

This guide walks you through training ARDEN from scratch on a single computer running **Debian 12 (Linux)** with one **NVIDIA GPU with 6 GB of VRAM** (for example a GTX 1660 Super).

> **Read this first**
> - ARDEN 1.0 [0.3B] has 299,204,864 parameters. Training it with AdamW needs about **4.8 GB of VRAM** just for the weights, gradients and optimizer state (all in fp32). Together with the CUDA context and activations, **6 GB is the practical minimum**. It is expected to fit with `--micro-bs 1 --grad-ckpt`, but this has not been measured with `tools/train.py`. Step 8 shows you how to check it in a minute. If it runs out of memory, you need a GPU with 8 GB or more.
> - The official run uses 2× NVIDIA T4 (16 GB each) at about 12,500 tokens/s. A single 6 GB card is much slower: expect **days to weeks** for the full schedule (22,875 steps, about 6 billion tokens).
> - **You must bring your own corpus.** Nex Bridge Solutions LLC does not provide the training corpus or instructions to obtain it, and you are responsible for having the rights to the data you use. See section 11 of the [LICENSE](../LICENSE).

## 1. Requirements

| Item | Recommendation |
|---|---|
| Operating system | Debian 12 "bookworm", 64-bit |
| GPU | NVIDIA, 6 GB of VRAM or more (Turing or newer recommended) |
| RAM | 16 GB or more |
| Disk | At least 30 GB free for a small corpus. Each checkpoint is about 3.6 GB, and the trainer refuses to save a checkpoint with less than **8 GB free** |
| Python | 3.11 (the default in Debian 12) |
| Corpus | Your own text in English, Spanish, Portuguese and French (see step 5) |

Tip: if your computer has a desktop environment, the desktop uses part of the GPU memory. Training from a text-only session (step 9) leaves all 6 GB for the model.

## 2. Install the NVIDIA driver

1. Enable the `contrib`, `non-free` and `non-free-firmware` components in `/etc/apt/sources.list`. Each `deb` line should end with `main contrib non-free non-free-firmware`.
2. Install the driver and reboot:

```bash
sudo apt update
sudo apt install -y linux-headers-$(dpkg --print-architecture) nvidia-driver firmware-misc-nonfree
sudo reboot
```

3. After the reboot, check that the GPU is visible:

```bash
nvidia-smi
```

You should see your GPU, its 6 GB of memory and a driver version of 525 or newer. You do **not** need to install the CUDA toolkit: the PyTorch wheels include the CUDA runtime.

## 3. Install the tools

```bash
sudo apt install -y git python3 python3-venv python3-pip
```

## 4. Get the code and create the environment

```bash
git clone https://github.com/nexbridgesolutions/Arden.git
cd Arden

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install tokenizers numpy gguf
```

Check that PyTorch sees the GPU:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The second value must be `True`.

## 5. Prepare your corpus

The tools read JSON Lines files. Create one folder per language (`en`, `es`, `pt`, `fr`) and put your text inside as `part_0000.jsonl`, `part_0001.jsonl`, and so on:

```
corpus/raw/
├── en/   part_0000.jsonl  part_0001.jsonl  ...  DONE
├── es/   ...
├── pt/   ...
└── fr/   ...
```

Each line of a part file is one document:

```json
{"id": "doc-000001", "text": "The full text of the document."}
```

The `id` must be unique inside its language. Each language folder also needs a small file named `DONE`, containing the total size of its text in bytes. Create all four with this command:

```bash
python3 - <<'EOF'
import json
from pathlib import Path

for lang in ["en", "es", "pt", "fr"]:
    folder = Path("corpus/raw") / lang
    docs = total = 0
    for part in sorted(folder.glob("part_*.jsonl")):
        with open(part, encoding="utf-8") as f:
            for line in f:
                docs += 1
                total += len(json.loads(line)["text"].encode("utf-8"))
    (folder / "DONE").write_text(f"docs={docs} bytes={total}")
    print(lang, docs, "documents", round(total / 1e6), "MB")
EOF
```

For good results, use a similar amount of text in each language. The official corpus has about 2.8 GB of text per language.

## 6. Train the tokenizer

```bash
python3 tools/train_tokenizer.py --raw corpus/raw --out corpus/vocab
```

This takes a balanced sample of each language (150 MB per language by default, set with `--mb-per-lang`) and trains a 32,000-token ByteLevel BPE tokenizer. It saves `corpus/vocab/tokenizer.json`. The model expects exactly 32,000 tokens, so use a corpus large enough to reach that size.

## 7. Tokenize the corpus

```bash
python3 tools/tokenize_corpus.py tokenize --raw corpus/raw --out corpus/bin --tok corpus/vocab/tokenizer.json
python3 tools/tokenize_corpus.py build --out corpus/bin
```

The first command converts each language to tokens. The second builds `corpus/bin/train.bin` and `corpus/bin/val.bin`, with the same number of tokens per language. The validation set takes 5 million tokens per language by default. If your corpus is small, lower it with `--val-mtokens`, for example `--val-mtokens 1`.

## 8. Check that the model fits in your GPU (smoke test)

Run three very small training steps. Nothing is saved:

```bash
python3 tools/train.py --data-dir corpus/bin --micro-bs 1 --grad-ckpt --global-seqs 8 --smoke 3
```

At the end it prints a line similar to `SMOKE OK | peak X.X GB | ... tok/s average`. The peak memory should be below your GPU's total (6 GB). If you see `CUDA out of memory`, see the troubleshooting section.

## 9. Train

Optional but recommended: free GPU memory by leaving the graphical session.

```bash
sudo systemctl isolate multi-user.target
```

(Log in again on the text console, go to the `Arden` folder and run `source venv/bin/activate`.)

Start training:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 tools/train.py --data-dir corpus/bin --ckpt-dir ckpt --micro-bs 1 --grad-ckpt --log-interval 1
```

What to expect:

- The script prints the parameter count (299.2M), the number of steps and the batch size, and then a line every 10 steps with the loss, perplexity, learning rate, gradient norm, speed and ETA.
- Every 500 steps it prints the validation loss (`VAL loss`).
- A checkpoint is saved to `ckpt/last.pt` every 60 minutes (change it with `--save-minutes`).
- By default the script stops cleanly after 10.5 hours (`--time-limit-hours`). To keep training, **run the same command again**: it resumes from `ckpt/last.pt`.
- Do not change `--epochs`, `--lr`, `--min-lr`, `--warmup` or `--global-seqs` when you resume. The learning-rate schedule depends on them.
- When all steps are done, it saves `ckpt/last.pt` and `ckpt/arden_1_0_final_fp16.pt`.

Useful options:

| Option | Meaning |
|---|---|
| `--epochs 2.31` | Total passes over your data (default). Lower it to train for a shorter time |
| `--global-seqs 512` | Sequences of 512 tokens per optimizer step. Must be a multiple of `--micro-bs` × number of GPUs |
| `--micro-bs 1` | Sequences processed at once. Keep it at 1 on 6 GB |
| `--grad-ckpt` | Saves memory at the cost of about 30% speed. Needed on 6 GB |
| `--save-minutes 60` | How often to save `ckpt/last.pt` |

With `--micro-bs 1` and the default `--global-seqs 512`, each optimizer step accumulates 512 small batches, so a single step takes a while (that is why the command above uses `--log-interval 1`, to print a line after every step). To get faster feedback you can lower `--global-seqs` (for example to 64), at the cost of a smaller batch.

## 10. Try the model

```bash
python3 tools/command.py "Once upon a time, in a small village," --ckpt ckpt/last.pt --vocab corpus/vocab
```

Early checkpoints produce incoherent text. The output improves as the validation loss goes down.

## 11. Export to GGUF (after training)

> This step has not been validated with final weights yet.

```bash
python3 tools/arden_to_gguf.py \
    --checkpoint ckpt/arden_1_0_final_fp16.pt \
    --tokenizer corpus/vocab/tokenizer.json \
    --outfile gguf/arden-0.3b-f16.gguf \
    --ftype f16
```

You can then use the file with llama.cpp or Ollama (`ollama create arden -f ollama/Modelfile`).

## Troubleshooting

| Problem | What to do |
|---|---|
| `torch.cuda.is_available()` is `False` | Check `nvidia-smi`. Reinstall the driver (step 2) and reboot |
| `CUDA out of memory` | Use `--micro-bs 1 --grad-ckpt`. Leave the graphical session (step 9). Close other programs that use the GPU. If it still fails, 6 GB is not enough: use a GPU with 8 GB or more |
| `WARNING: only X GB free, not saving` | Free at least 8 GB of disk space on the drive that holds `ckpt/` |
| `unexpected config (expected 512 context and 32,000 vocab)` | `core/config.py` was modified. The trainer only accepts 512 tokens of context and a 32,000-token vocabulary |
| `global-seqs (...) must be a multiple of micro-bs*GPUs (...)` | Make `--global-seqs` a multiple of `--micro-bs` times the number of GPUs |
| Loss becomes `nan` or jumps up | Stop, go back to the last good checkpoint and do not change the learning-rate settings |
| Training stopped by itself after 10.5 hours | This is expected. Run the same command again to resume |

## Need help?

If you want to buy the prepared corpus, need support with training, fine-tuning or any other related service, contact Nex Bridge Solutions LLC at **support@nexbridgesolution.com** or by phone at **+1 (480) 535-0501**. We speak English and Spanish.

## Responsibility

You are responsible for the corpus you use and for any model you train. Nex Bridge Solutions LLC is only responsible for the official ARDEN model it publishes on Hugging Face. See sections 11 and 12 of the [LICENSE](../LICENSE).
