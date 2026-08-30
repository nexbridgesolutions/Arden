<div align="center">

# ARDEN AI

### A multilingual language model built from scratch — ES / EN / PT / FR

**English** | [Español](#)

[![License](https://img.shields.io/badge/License-Arden%20Community%20License%20v1.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-green.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-red.svg)](https://pytorch.org)
[![Parameters](https://img.shields.io/badge/Parameters-280M-orange.svg)]()
[![Status](https://img.shields.io/badge/Status-Training-yellow.svg)]()
[![Donate](https://img.shields.io/badge/Donate-PayPal-blue.svg)](https://www.paypal.com/donate/?hosted_button_id=JCD9TVF8KLDA6)
</div>

---

The Arden project aims to pretrain a family of multilingual language models **focused on the languages of the Americas** — Spanish, English, Portuguese, and French — **built entirely from scratch in PyTorch** — no pretrained weights, no model forks. The current model, **ARDEN 1.0 (280M parameters)**, is being pretrained on consumer hardware: a single NVIDIA GTX 1660 Super with 6GB of VRAM. 🚀
- 💚 **Support this project:** [Donate via PayPal](https://www.paypal.com/donate/?hosted_button_id=JCD9TVF8KLDA6) — Donations fund ARDEN AI, our open-source project. They pay for more compute — help us train this AI for you.

Over 1 billion people across North, Central, and South America speak these four languages as their first language. Arden was designed from the tokenizer up to serve them — not as an afterthought, but as the core mission.

Yes, you read that right — 6GB on a consumer GPU. Arden is proof that you don't need a datacenter to start building language models. The project scales progressively: each phase trains a larger model on better hardware, reusing the same codebase, tokenizer, and corpus pipeline.

Arden is developed and owned by **[Nex Bridge Solutions LLC](https://nexbridgesolutions.com)** (Arizona, USA), led by **David Ernesto Arriaga Pineda**.

## News

- **2026-07**: **Arden 1.0 (280M)** — First public GGUF release. ByteLevel BPE tokenizer, 57k training steps on 23GB proprietary corpus. Available on [Hugging Face](https://huggingface.co/nexbridgesolutions/Arden-1.0-280M) and Ollama.
- **2026-06**: Full-parameter training on GTX 1660 Super 6GB started. ByteLevel BPE tokenizer adopted for native llama.cpp/Ollama compatibility.
- **2026-06**: Migrated training from CPU (Xeon, Dell PowerEdge T110 II) to GPU (GTX 1050 → GTX 1660 Super). ~200x speedup.
- **2026-06**: Initial release of the Arden architecture, tokenizer, data pipeline and training loop. Licensed under the Arden Community License v1.0.

## Releases Schedule

We will roll out intermediate checkpoints as training progresses, in the spirit of open development.

**Base models:**

| Phase | Checkpoint          | Params | Hardware                        | Status        | Download |
|-------|---------------------|--------|---------------------------------|---------------|----------|
| 1     | arden-0.2b-step-50k | 180.7M | GTX 1050 2GB (frozen backbone)  | ✅ Completed  | —        |
| 2     | arden-1.0-280M      | 280M   | GTX 1660 Super 6GB (full)       | ✅ Released   | [🤗 HF](https://huggingface.co/nexbridgesolutions/Arden-1.0-280M) |
| 3     | arden-1.0-500M      | ~500M  | GTX 1660 Super 6GB              | 📋 Planned    | —        |
| 4     | arden-1.1b          | ~1.1B  | 12GB+ VRAM GPU                  | 📋 Planned    | —        |

**Chat models:**

| Checkpoint           | Base           | Finetuning                        | Status      |
|----------------------|----------------|-----------------------------------|-------------|
| arden-1.0-chat-v0.1  | arden-1.0-280M | Identity + conversational dataset | 📋 Planned  |


## Potential Use Cases

Small multilingual models are useful for many applications:

- **Local, private text generation** in Spanish and English — no internet connection, no data leaving your machine.
- **Deployment on modest hardware** — runs entirely on CPU via llama.cpp; a 4-bit quantized Arden 1.0 weighs roughly 160MB.
- **A reference codebase** for anyone who wants to pretrain a language model from scratch in pure PyTorch — without diving into Megatron-LM, FSDP or multi-node complexity. Every component (attention, tokenizer, training loop, data pipeline) is readable in a single afternoon.
- **A foundation for the Americas** — Arden treats Spanish, Portuguese, English and French as first-class languages, built to serve over 1 billion people across North, Central, and South America.

## Training Details

| Setting               | Description                                                                  |
|-----------------------|------------------------------------------------------------------------------|
| Parameters            | 308,585,984 (280M)                                                           |
| Architecture          | Decoder-only Transformer (GPT-style), pre-LayerNorm, GELU                   |
| Model Size            | Layers: 26, Heads: 14, Embedding Size: 896, Intermediate Size: 3584         |
| Tied Embeddings       | Yes                                                                          |
| Sequence Length       | 512                                                                          |
| Tokenizer             | ByteLevel BPE, 32,000 vocab, proprietary corpus                             |
| Batch Size            | 1 × 8 gradient accumulation (effective batch 8)                             |
| Learning Rate         | 3e-4, cosine decay with 1,000 warmup steps                                  |
| Training Data         | arden_corpus_v1 (proprietary, ~23GB, curated by Nex Bridge Solutions LLC)   |
| Combined Dataset Size | ~23GB — 50 shards, 512 token chunks                                         |
| Precision             | float32 (AMP-ready), F16 GGUF export                                        |
| Hardware              | 1× NVIDIA GTX 1660 Super 6GB                                                |
| Checkpointing         | Time-based (every 4h) + best-model on every eval, automatic resume          |

### Training strategy: full-parameter training

Arden 1.0 (280M) is trained with all parameters active from the start on the GTX 1660 Super 6GB. Earlier phases on the GTX 1050 2GB used progressive unfreezing due to VRAM constraints — that constraint no longer applies at this stage.

The codebase supports CPU-only training, single-GPU CUDA training with AMP, streaming datasets (train on corpora larger than RAM), and automatic resume from the most recent checkpoint.

## Project Structure

```
arden/
├── core/
│   ├── attention.py         # Multi-head self-attention
│   ├── config.py            # Master configuration (model / training / data)
│   ├── model.py             # ArdenModel — decoder-only Transformer
│   └── tokenizer.py         # ByteLevel BPE tokenizer ES/EN/PT/FR
├── data/
│   └── preprocessor.py      # Tokenization & train/val/test splits
├── tools/
│   ├── arden_to_gguf.py     # PyTorch → GGUF converter
│   ├── train_tokenizer.py   # ByteLevel BPE tokenizer training
│   └── inject_identity.py   # Identity corpus injection
├── ollama/
│   └── Modelfile            # Ollama model definition
├── train.py                 # Training loop (resume, AMP)
├── test_arden.py            # Quick inference sanity check
└── LICENSE                  # Arden Community License v1.0
```

## Pretrain

```bash
# 1. Environment
python3 -m venv venv && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install tokenizers datasets psutil gguf

# 2. Train the tokenizer
python3 tools/train_tokenizer.py

# 3. Prepare the corpus
python3 data/preprocessor.py

# 4. Train (resumes automatically from the latest checkpoint)
python3 train.py

# 5. Export to GGUF
python3 tools/arden_to_gguf.py \
    --checkpoint checkpoints/best_model.pt \
    --tokenizer data/vocab/tokenizer.json \
    --tokenizer-meta data/vocab/tokenizer_meta.json \
    --outfile gguf/arden-280m-f16.gguf \
    --ftype f16
```

## Run with Ollama

```bash
ollama run nexbridgesolutions/arden-1.0
```

## License

Arden is released under the **Arden Community License v1.0**:

- ✅ Free for personal use, research, and education
- ✅ Free for internal evaluation
- ❌ Hosting Arden as a service requires a commercial agreement
- ❌ Embedding Arden in commercial products requires a commercial agreement

For commercial licensing: **legal@nexbridgesolutions.com**

## TODO

This project is under active development. Community feedback is highly appreciated.

- [x] Architecture, tokenizer and data pipeline from scratch
- [x] CPU and single-GPU CUDA training with automatic resume
- [x] ByteLevel BPE tokenizer (llama.cpp/Ollama compatible)
- [x] Proprietary multilingual corpus (arden_corpus_v1, ~23GB)
- [x] Complete Phase 1 training (50k steps, GTX 1050)
- [x] Full-parameter training on GTX 1660 Super 6GB
- [x] Identity corpus injection
- [x] GGUF conversion for Ollama / llama.cpp
- [x] Hugging Face publication
- [ ] Arden 1.0 full training completion (target: 2027)
- [ ] Arden 1.0-500M
- [ ] Arden 1.1B
- [ ] Chat fine-tuning
- [ ] Evaluation on multilingual benchmarks

## Frequently Asked Questions

#### 1. Why train such a small model on such modest hardware?

Because the alternative was not training at all. Arden is built in Central America, self-funded, with no institutional backing — and we believe the barrier to entry for language model research should be a $100 used GPU, not a GPU cluster. Every optimization in this codebase (streaming datasets, time-based checkpointing for unreliable power, ByteLevel tokenizer for native Ollama compatibility) exists because it had to.

#### 2. Is Arden competitive with TinyLlama / Qwen / Gemma?

Not yet, and we won't pretend otherwise. Those models were trained on trillions of tokens with hundreds of GPUs. Arden's value is different: a fully owned, fully transparent, multilingual-first model with a readable codebase, growing in public — checkpoint by checkpoint.

#### 3. Why ES/EN/PT/FR?

These are the four dominant languages of the Americas. Over 1 billion people across North, Central, and South America speak Spanish, English, Portuguese, or French as their first language. Most small open models treat these languages — especially Spanish and Portuguese — as secondary. Arden was designed multilingual from the tokenizer up, with America as its primary focus.

## About

**Arden** is developed and owned by **Nex Bridge Solutions LLC** (Arizona, USA), led by **David Ernesto Arriaga Pineda**.

- 🌐 [nexbridgesolutions.com](https://nexbridgesolutions.com)
- 📧 sales@nexbridgesolutions.com
- 🤗 [Hugging Face](https://huggingface.co/nexbridgesolutions/Arden-1.0-280M)
- Donations:  https://www.paypal.com/donate/?hosted_button_id=JCD9TVF8KLDA6

## Citation

If you find this work valuable:

```bibtex
@misc{arriagapineda2027arden,
  title  = {Arden: A Multilingual Language Model Built From Scratch on Consumer Hardware},
  author = {Arriaga Pineda, David Ernesto},
  year   = {2027},
  url    = {https://github.com/nexbridgesolutions/Arden}
}
```

---

<div align="center">

**Copyright 2026-2027 Nex Bridge Solutions LLC**

*"Building AI from scratch, one token at a time."*

</div>
