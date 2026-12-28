<div align="center">

# ARDEN AI

### A multilingual language model built from scratch — ES / EN / PT / FR

[![License](https://img.shields.io/badge/License-Arden%20Community%20License%20v1.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-green.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-red.svg)](https://pytorch.org)
[![Parameters](https://img.shields.io/badge/Parameters-299M-orange.svg)]()
[![Status](https://img.shields.io/badge/Status-Released-brightgreen.svg)](https://huggingface.co/nexbridgesolutions/Arden-1.0-0.3B)
[![Donate](https://img.shields.io/badge/Donate-PayPal-blue.svg)](https://www.paypal.com/donate/?hosted_button_id=JCD9TVF8KLDA6)
</div>

---

The Arden project pretrains a family of multilingual language models **focused on the languages of the Americas** — Spanish, English, Portuguese, and French — **built entirely from scratch in PyTorch**: no pretrained weights, no model forks.

The first model of the family is **ARDEN 1.0 [0.3B]** (299.2M parameters), a decoder-only Transformer pretrained on two NVIDIA T4 GPUs.

Over 1 billion people across North, Central, and South America speak these four languages as their first language. Arden was designed from the tokenizer up to serve them.

- 💚 **Support this project:** [Donate via PayPal](https://www.paypal.com/donate/?hosted_button_id=JCD9TVF8KLDA6) — donations pay for more compute.

Arden is developed and owned by **[Nex Bridge Solutions LLC](https://nexbridgesolutions.com)** (Arizona, USA), led by **David Arriaga**.

## Status

| Model            | Params | Status                                   |
|------------------|--------|------------------------------------------|
| ARDEN 1.0 [0.3B] | 299.2M | ✅ Pretrained (22,875 steps) and released |

Final validation loss: **2.4638** (perplexity 11.7) at step 22,875.

**Download:** ARDEN 1.0 [0.3B] is published by Nex Bridge Solutions LLC on [Hugging Face](https://huggingface.co/nexbridgesolutions/Arden-1.0-0.3B) in GGUF format (F16 and Q8_0). It is the only version 1.0 model of the project. It is a base model: it continues text, it is not a chat assistant, and it can state wrong facts.

## Roadmap

**Versioning:** the number is the model generation and the size is the variant. **ARDEN 1.0 exists only as the 0.3B model.** The larger models (0.5B, 1.1B and 3B) belong to **ARDEN 2.0**.

1. **ARDEN 1.0 [0.3B]** — pretraining, GGUF export and publication. *(done; per-language evaluation pending)*
2. **ARDEN 1.0 [0.3B] chat** — identity and conversational fine-tuning of the 0.3B base. *(available commercially; not publicly released — contact Nex Bridge Solutions LLC)*
3. **ARDEN 2.0 [0.5B]** — longer context. *(planned)*
4. **ARDEN 2.0 [1.1B]** — *(planned, needs more compute)*
5. **ARDEN 2.0 [3B]** — *(planned, needs more compute)*

## Model: ARDEN 1.0 [0.3B]

| Setting            | Value                                                                    |
|--------------------|--------------------------------------------------------------------------|
| Parameters         | 299,204,864 (299.2M)                                                     |
| Architecture       | Decoder-only Transformer, pre-LayerNorm, GELU, learned positional embeddings |
| Layers             | 28                                                                       |
| Heads              | 14 (head dimension 64)                                                   |
| Embedding size     | 896                                                                      |
| Feed-forward size  | 3,584                                                                    |
| Tied embeddings    | Yes                                                                      |
| Context length     | 512 tokens                                                               |
| Tokenizer          | ByteLevel BPE, 32,000 vocab, trained on en/es/pt/fr (equal sample per language) |
| Special tokens     | `<PAD> <UNK> <BOS> <EOS> <MASK> <USER> <ASSISTANT> <SYSTEM>`            |
| Attention          | PyTorch `scaled_dot_product_attention` (causal)                          |

## Training details

| Setting              | Value                                                                       |
|----------------------|-----------------------------------------------------------------------------|
| Objective            | Causal language modeling (next-token prediction)                            |
| Corpus               | Proprietary prepared corpus of Nex Bridge Solutions LLC (text sourced from Wikipedia), ~11.3 GB across EN / ES / PT / FR (~2.8 GB each) |
| Tokenized size       | 2.596B training tokens (5,070,125 blocks of 512 tokens) + validation split  |
| Training length      | 2.31 epochs = 22,875 steps ≈ 6.0B tokens                                    |
| Batch size           | 512 sequences × 512 tokens = 262,144 tokens per step (8 per GPU × 2 GPUs × 32 accumulation steps) |
| Optimizer            | AdamW (β = 0.9 / 0.95, weight decay 0.1), gradient clipping 1.0            |
| Learning rate        | 4e-4 peak, cosine decay to 4e-5, 1,000 warmup steps                         |
| Precision            | fp16 mixed precision with GradScaler                                        |
| Dropout              | 0.0                                                                         |
| Hardware             | 2× NVIDIA T4, DistributedDataParallel                              |
| Throughput           | ~12,500 tokens/s, ~12 GB peak VRAM per GPU                                  |
| Checkpointing        | Every 30 minutes, automatic resume across sessions (~9 h per session)       |

## Project structure

```
arden/
├── core/
│   ├── attention.py         # Multi-head self-attention (SDPA)
│   ├── config.py            # Model / training / data configuration
│   ├── model.py             # ArdenModel — decoder-only Transformer
│   └── tokenizer.py         # ByteLevel BPE tokenizer ES/EN/PT/FR
├── tools/
│   ├── train_tokenizer.py   # Train the 32k ByteLevel BPE tokenizer
│   ├── tokenize_corpus.py   # Corpus → train.bin / val.bin (uint16)
│   ├── train.py             # Pretraining loop (DDP, fp16, resume)
│   ├── command.py           # CLI text generation
│   └── arden_to_gguf.py     # PyTorch → GGUF converter
├── Documentation/
│   └── HowToTrain.md        # Step-by-step training guide (Debian + 6 GB NVIDIA GPU)
├── ollama/
│   └── Modelfile            # Ollama model definition
└── LICENSE                  # Arden Community License v1.0
```

## Pretrain

A complete step-by-step guide for Debian Linux with a 6 GB NVIDIA GPU is in [Documentation/HowToTrain.md](Documentation/HowToTrain.md). In short:

```bash
# 1. Environment
python3 -m venv venv && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install tokenizers numpy gguf

# 2. Train the tokenizer (you must provide your own corpus, see "Training data")
python3 tools/train_tokenizer.py

# 3. Tokenize the corpus, then build the balanced train.bin / val.bin
python3 tools/tokenize_corpus.py tokenize
python3 tools/tokenize_corpus.py build

# 4. Train (resumes automatically from the latest checkpoint)
torchrun --nproc_per_node=2 tools/train.py
```

**Requirements for training**
- NVIDIA GPU(s) with CUDA (the training script does not run on CPU). The official run uses 2× T4 (16 GB), with ~12 GB of VRAM per GPU at the default `--micro-bs 8`.
- With less memory, lower `--micro-bs` (e.g. 4, 2 or 1) and/or add `--grad-ckpt`. The global batch stays 512 sequences; `--global-seqs` must be a multiple of `--micro-bs` × number of GPUs. For one GPU use `--nproc_per_node=1`.
- A corpus large enough for the 32,000-token vocabulary and for the validation split (`--val-mtokens`, default 5M tokens per language; lower it only for small tests).
- Training runs until it completes `--epochs` (default 2.31) and can be interrupted and relaunched with the same command: it resumes from `ckpt/last.pt`.

### Training data

The corpus used to train ARDEN 1.0 [0.3B] is the property of Nex Bridge Solutions LLC. **It is not distributed, and we do not provide it or instructions to obtain it** (see section 11 of the [LICENSE](LICENSE)). To use the training code, bring your own corpus, for which you are responsible for holding the rights. Nex Bridge Solutions LLC is not responsible for models trained on corpora used without the proper license. The tools expect, per language (`en`, `es`, `pt`, `fr`), JSON Lines files named `part_*.jsonl` with `id` and `text` fields, plus a `DONE` file with the total size (`bytes=<n>`), under `context/data/raw/wiki/<lang>/` by default (configurable with `--raw`).

The training script saves `ckpt/last.pt` and, when training completes, `ckpt/arden_1_0_final_fp16.pt`.

## Generate text

```bash
python3 tools/command.py "Once upon a time, in a small village," --ckpt ckpt/last.pt
```

## GGUF / Ollama

Ready-made GGUF files are on [Hugging Face](https://huggingface.co/nexbridgesolutions/Arden-1.0-0.3B). To convert your own checkpoint:

```bash
python3 tools/arden_to_gguf.py \
    --checkpoint ckpt/arden_1_0_final_fp16.pt \
    --tokenizer context/data/vocab/tokenizer.json \
    --outfile gguf/arden-0.3b-f16.gguf \
    --ftype f16

ollama create arden -f ollama/Modelfile
```

## Official release and responsibility

The only model Nex Bridge Solutions LLC is responsible for is the official ARDEN model published by the company on Hugging Face through its official channels ([huggingface.co/nexbridgesolutions](https://huggingface.co/nexbridgesolutions)). Any other model, including those trained or derived by third parties with this code, is outside that responsibility. This includes fine-tuning: the company is not responsible for fine-tuned models, the data used to fine-tune them, or their results (see section 12 of the [LICENSE](LICENSE)).

## License

Arden is released under the **Arden Community License v1.0**:

- ✅ Free for personal use, research, and education
- ✅ Free for internal evaluation
- ❌ Hosting Arden as a service requires a commercial agreement
- ❌ Embedding Arden in commercial products requires a commercial agreement

For commercial licensing: **legal@nexbridgesolutions.com**

## TODO

- [x] Architecture, tokenizer and data pipeline from scratch
- [x] Proprietary multilingual corpus (EN / ES / PT / FR) prepared and tokenized
- [x] Multi-GPU (DDP, fp16) training with automatic resume
- [x] ARDEN 1.0 [0.3B] pretraining complete (22,875 steps)
- [ ] Evaluation (perplexity per language, generation tests)
- [x] GGUF conversion and Ollama smoke test
- [ ] llama.cpp validation
- [x] Public release of weights
- [ ] ARDEN 2.0 [0.5B]
- [ ] ARDEN 2.0 [1.1B]
- [ ] ARDEN 2.0 [3B]

## Frequently asked questions

#### 1. Why train a small model?

Because the barrier to entry for language model research should be a few GPU-hours, not a GPU cluster. Arden is built in Central America, self-funded, with no institutional backing. A 0.3B model can be pretrained, understood and run on modest hardware, and it proves the pipeline before scaling up.

#### 2. Is Arden competitive with TinyLlama / Qwen / Gemma?

No, and it does not try to be yet. Those models were trained on trillions of tokens. Arden 1.0 [0.3B] sees about 6 billion tokens. Its value is a fully owned, fully transparent, multilingual-first model with a readable codebase.

#### 3. Why ES/EN/PT/FR?

These are the four dominant languages of the Americas. Most small open models treat Spanish and Portuguese as secondary. Arden was designed multilingual from the tokenizer up, with the Americas as its primary focus.

## Contact and services

Do you want to buy the prepared corpus, get support with training, fine-tune a model, or need another related service? Contact Nex Bridge Solutions LLC:

- 📧 support@nexbridgesolution.com
- 📞 +1 (480) 535-0501
- 🗣️ We speak English and Spanish.

## About

**Arden** is developed and owned by **Nex Bridge Solutions LLC** (Arizona, USA).

- 🌐 [nexbridgesolutions.com](https://nexbridgesolutions.com)
- 📧 sales@nexbridgesolutions.com
- Donations: https://www.paypal.com/donate/?hosted_button_id=JCD9TVF8KLDA6

## Citation

```bibtex
@misc{arden2026,
  title  = {Arden: A Multilingual Language Model Built From Scratch},
  author = {Nex Bridge Solutions LLC},
  year   = {2026},
  url    = {https://github.com/nexbridgesolutions/Arden}
}
```

---

<div align="center">

**Copyright 2026 Nex Bridge Solutions LLC**

</div>
