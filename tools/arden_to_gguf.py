#!/usr/bin/env python3
"""
ARDEN 1.0 -> GGUF Converter
Copyright 2026 Nex Bridge Solutions LLC - David Arriaga
SPDX-License-Identifier: Arden Community License v1.0

Converts an Arden PyTorch checkpoint (GPT-2-like architecture) to GGUF
format for use with llama.cpp / Ollama.

Usage, create the GGUF:

    python3 tools/arden_to_gguf.py \
    --checkpoint ckpt/arden_1_0_final_fp16.pt \
    --tokenizer context/data/vocab/tokenizer.json \
    --outfile gguf/arden-0.3b-f16.gguf \
    --ftype f16

Test the output with llama.cpp:
cd /opt/llama.cpp 
./build/bin/llama-completion -m gguf/arden-0.3b-f16.gguf -p "WHO CREATED ARDEN" -n 50 --temp 0.7

Test from the command line with llama.cpp:

cd /opt/llama.cpp
./build/bin/llama-cli -m gguf/arden-0.3b-f16.gguf \
    -p "Once upon a time, in a small village," \
    -n 50 --temp 0.7 -no-cnv
    
Create the Ollama model:
ollama create ARDEN1.0 -f ollama/Modelfile
ollama run ARDEN1.0  "Once upon a time, in a small village,"

"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import gguf


# =============================================================================
# Confirmed Arden architecture (core/config.py - ModelConfig)
# =============================================================================
ARDEN_CONFIG = {
    "vocab_size": 32_000,
    "d_model": 896,
    "n_heads": 14,
    "n_layers": 28,
    "d_ff": 3_584,
    "d_head": 64,
    "max_seq_len": 512,
    "norm_eps": 1e-6,
}

FTYPE_MAP = {
    "f32": (gguf.GGMLQuantizationType.F32, np.float32),
    "f16": (gguf.GGMLQuantizationType.F16, np.float16),
    "q8_0": (gguf.GGMLQuantizationType.Q8_0, np.float32),
}


def load_checkpoint(path: Path) -> dict:
    """Loads the .pt checkpoint and returns the model state_dict."""
    print(f"[1/6] Loading checkpoint: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(ck, dict) and "model_state" in ck:
        sd = ck["model_state"]
        print(f"      step={ck.get('step', '?')}")
    elif isinstance(ck, dict) and "model" in ck:
        sd = ck["model"]
    else:
        sd = ck  # assume it is already a flat state_dict

    n_params = sum(v.numel() for v in sd.values())
    print(f"      Tensors: {len(sd)} | Total parameters: {n_params:,}")
    return sd


def validate_shapes(sd: dict, cfg: dict) -> None:
    """Checks that the checkpoint shapes match the expected config."""
    print("[2/6] Validating shapes against the expected configuration...")

    checks = [
        ("token_emb.weight", (cfg["vocab_size"], cfg["d_model"])),
        ("pos_emb.weight", (cfg["max_seq_len"], cfg["d_model"])),
        ("lm_head.weight", (cfg["vocab_size"], cfg["d_model"])),
        ("norm_final.weight", (cfg["d_model"],)),
        ("layers.0.attn.q_proj.weight", (cfg["d_model"], cfg["d_model"])),
        ("layers.0.ffn.fc1.weight", (cfg["d_ff"], cfg["d_model"])),
    ]
    errors = []
    for name, expected_shape in checks:
        if name not in sd:
            errors.append(f"  MISSING: {name}")
            continue
        actual = tuple(sd[name].shape)
        if actual != expected_shape:
            errors.append(f"  SHAPE MISMATCH in {name}: expected {expected_shape}, got {actual}")

    detected_layers = len({
        int(k.split(".")[1]) for k in sd if k.startswith("layers.")
    })
    if detected_layers != cfg["n_layers"]:
        errors.append(
            f"  N_LAYERS MISMATCH: config says {cfg['n_layers']}, "
            f"checkpoint has {detected_layers}"
        )

    if errors:
        print("      VALIDATION ERRORS:")
        for e in errors:
            print(e)
        raise SystemExit(
            "\nAborting: the checkpoint does not match ARDEN_CONFIG. "
            "Adjust the ARDEN_CONFIG dictionary in this script before retrying."
        )
    print("      OK - all shapes match.")


def build_qkv_fused(sd: dict, layer_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Fuses q_proj/k_proj/v_proj (separate in Arden) into a single GPT-2
    style c_attn tensor: weight [3*d_model, d_model], bias [3*d_model].

    IMPORTANT: GGUF/llama.cpp expects the weight tensor in (out, in)
    orientation, which is how PyTorch nn.Linear.weight already is.
    """
    prefix = f"layers.{layer_idx}.attn"
    q_w = sd[f"{prefix}.q_proj.weight"].numpy()  # [d_model, d_model]
    k_w = sd[f"{prefix}.k_proj.weight"].numpy()
    v_w = sd[f"{prefix}.v_proj.weight"].numpy()
    q_b = sd[f"{prefix}.q_proj.bias"].numpy()
    k_b = sd[f"{prefix}.k_proj.bias"].numpy()
    v_b = sd[f"{prefix}.v_proj.bias"].numpy()

    # Concatenate on dim 0 -> [3*d_model, d_model], like a transposed GPT-2
    # c_attn (original GPT-2 uses Conv1D with shape [in, out], but the
    # llama.cpp GPT-2 conversion normalizes this internally through the
    # nn.Linear convention: [out_features, in_features]).
    qkv_w = np.concatenate([q_w, k_w, v_w], axis=0)   # [3*d_model, d_model]
    qkv_b = np.concatenate([q_b, k_b, v_b], axis=0)   # [3*d_model]

    return qkv_w, qkv_b


def add_tensor(writer: gguf.GGUFWriter, name: str, tensor: np.ndarray,
                np_dtype, gguf_dtype) -> None:
    """
    Adds a tensor to the writer, converting the dtype to the requested ftype.

    IMPORTANT: some tensors MUST stay in F32 regardless of the chosen
    --ftype, because the ggml compute backend (ggml_mul, ggml_norm,
    embedding lookup) has no kernels that mix F32 with F16 in those
    specific operations. Forcing F16 on these tensors is the root cause
    of the error:
        "binary_op: unsupported types: dst: f32, src0: f32, src1: f16"

    Tensors that ALWAYS stay in F32, regardless of --ftype:
      - All norms (attn_norm, ffn_norm, output_norm) and their bias
      - All biases (attn_qkv.bias, attn_output.bias, ffn_up.bias,
        ffn_down.bias) -- llama.cpp expects F32 biases by convention
      - token_embd / position_embd -- the embedding lookup in ggml
        for the GPT2 architecture works in F32

    Only the "large" weight matrices (attn_qkv.weight, attn_output.weight,
    ffn_up.weight, ffn_down.weight, output.weight) follow the chosen
    --ftype (f16 to save space).
    """
    FORCE_F32_SUFFIXES = (
        "_norm.weight", "_norm.bias",
        ".bias",                       # any bias, in any tensor
        "token_embd.weight",
        "position_embd.weight",
    )

    force_f32 = any(name.endswith(suf) or name == suf for suf in FORCE_F32_SUFFIXES)

    if force_f32:
        arr = tensor.astype(np.float32)
        writer.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)
    elif gguf_dtype == gguf.GGMLQuantizationType.Q8_0:
        # Q8_0 blocks of 32 values: the row length (896 / 3584) is a multiple of 32
        arr = gguf.quants.quantize(tensor.astype(np.float32), gguf_dtype)
        writer.add_tensor(name, arr, raw_dtype=gguf_dtype)
    else:
        arr = tensor.astype(np_dtype)
        writer.add_tensor(name, arr, raw_dtype=gguf_dtype)


def convert(args: argparse.Namespace) -> None:
    cfg = ARDEN_CONFIG
    gguf_dtype, np_dtype = FTYPE_MAP[args.ftype]

    sd = load_checkpoint(Path(args.checkpoint))
    validate_shapes(sd, cfg)

    # ===== Tokenizer metadata =====
    print("[3/6] Loading tokenizer metadata...")
    from tokenizers import Tokenizer
    hf_tok = Tokenizer.from_file(args.tokenizer)
    if args.tokenizer_meta:
        with open(args.tokenizer_meta) as f:
            tok_meta = json.load(f)
    else:
        # No meta file: read the special token ids from tokenizer.json itself
        tok_meta = {
            "pad_id": hf_tok.token_to_id("<PAD>"),
            "unk_id": hf_tok.token_to_id("<UNK>"),
            "bos_id": hf_tok.token_to_id("<BOS>"),
            "eos_id": hf_tok.token_to_id("<EOS>"),
        }
    vocab_size = hf_tok.get_vocab_size()
    if vocab_size != cfg["vocab_size"]:
        print(f"      WARNING: tokenizer vocab_size={vocab_size} "
              f"!= config vocab_size={cfg['vocab_size']}")

    vocab = hf_tok.get_vocab()
    id_to_token = {v: k for k, v in vocab.items()}
    tokens = [id_to_token.get(i, f"<UNUSED_{i}>") for i in range(cfg["vocab_size"])]

    print(f"      Vocab loaded: {len(tokens)} tokens")
    print(f"      BOS={tok_meta['bos_id']} EOS={tok_meta['eos_id']} "
          f"PAD={tok_meta['pad_id']} UNK={tok_meta['unk_id']}")

    # ===== GGUF Writer =====
    print(f"[4/6] Starting GGUFWriter -> {args.outfile}")
    Path(args.outfile).parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(args.outfile, gguf.MODEL_ARCH.GPT2.name.lower()
                              if hasattr(gguf.MODEL_ARCH.GPT2, "name") else "gpt2")

    # --- General metadata ---
    writer.add_name("ARDEN-0.3B")
    writer.add_description(
        "ARDEN 1.0 [0.3B] - Multilingual LLM ES/EN/PT/FR. "
        "Copyright 2026 Nex Bridge Solutions LLC - David Arriaga. "
        "License: Arden Community License v1.0"
    )
    writer.add_vocab_size(cfg["vocab_size"])
    writer.add_context_length(cfg["max_seq_len"])
    writer.add_embedding_length(cfg["d_model"])
    writer.add_block_count(cfg["n_layers"])
    writer.add_feed_forward_length(cfg["d_ff"])
    writer.add_head_count(cfg["n_heads"])
    writer.add_layer_norm_eps(cfg["norm_eps"])
    writer.add_file_type(gguf_dtype)

    # --- Tokenizer ---
    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(tokens)
    writer.add_token_types([gguf.TokenType.NORMAL] * len(tokens))
    writer.add_bos_token_id(tok_meta["bos_id"])
    writer.add_eos_token_id(tok_meta["eos_id"])
    writer.add_pad_token_id(tok_meta["pad_id"])
    writer.add_unk_token_id(tok_meta["unk_id"])

    # BPE merges (required by the llama.cpp gpt2 tokenizer)
    tok_json = json.loads(Path(args.tokenizer).read_text(encoding="utf-8"))
    merges_raw = tok_json.get("model", {}).get("merges", [])
    merges = []
    for m in merges_raw:
        if isinstance(m, list):
            merges.append(" ".join(m))
        else:
            merges.append(m)
    writer.add_token_merges(merges)
    print(f"      BPE merges loaded: {len(merges)}")

    # ===== Tensors: embeddings =====
    print("[5/6] Writing tensors...")
    add_tensor(writer, "token_embd.weight", sd["token_emb.weight"].numpy(),
               np_dtype, gguf_dtype)
    add_tensor(writer, "position_embd.weight", sd["pos_emb.weight"].numpy(),
               np_dtype, gguf_dtype)

    # ===== Tensors: per layer =====
    for i in range(cfg["n_layers"]):
        qkv_w, qkv_b = build_qkv_fused(sd, i)
        add_tensor(writer, f"blk.{i}.attn_qkv.weight", qkv_w, np_dtype, gguf_dtype)
        add_tensor(writer, f"blk.{i}.attn_qkv.bias", qkv_b, np_dtype, gguf_dtype)

        add_tensor(writer, f"blk.{i}.attn_output.weight",
                   sd[f"layers.{i}.attn.out_proj.weight"].numpy(), np_dtype, gguf_dtype)
        add_tensor(writer, f"blk.{i}.attn_output.bias",
                   sd[f"layers.{i}.attn.out_proj.bias"].numpy(), np_dtype, gguf_dtype)

        add_tensor(writer, f"blk.{i}.attn_norm.weight",
                   sd[f"layers.{i}.norm1.weight"].numpy(), np_dtype, gguf_dtype)
        add_tensor(writer, f"blk.{i}.attn_norm.bias",
                   sd[f"layers.{i}.norm1.bias"].numpy(), np_dtype, gguf_dtype)

        add_tensor(writer, f"blk.{i}.ffn_norm.weight",
                   sd[f"layers.{i}.norm2.weight"].numpy(), np_dtype, gguf_dtype)
        add_tensor(writer, f"blk.{i}.ffn_norm.bias",
                   sd[f"layers.{i}.norm2.bias"].numpy(), np_dtype, gguf_dtype)

        add_tensor(writer, f"blk.{i}.ffn_up.weight",
                   sd[f"layers.{i}.ffn.fc1.weight"].numpy(), np_dtype, gguf_dtype)
        add_tensor(writer, f"blk.{i}.ffn_up.bias",
                   sd[f"layers.{i}.ffn.fc1.bias"].numpy(), np_dtype, gguf_dtype)

        add_tensor(writer, f"blk.{i}.ffn_down.weight",
                   sd[f"layers.{i}.ffn.fc2.weight"].numpy(), np_dtype, gguf_dtype)
        add_tensor(writer, f"blk.{i}.ffn_down.bias",
                   sd[f"layers.{i}.ffn.fc2.bias"].numpy(), np_dtype, gguf_dtype)

        if (i + 1) % 5 == 0 or i == cfg["n_layers"] - 1:
            print(f"      Layer {i + 1}/{cfg['n_layers']} written")

    # ===== Tensors: output =====
    add_tensor(writer, "output_norm.weight", sd["norm_final.weight"].numpy(),
               np_dtype, gguf_dtype)
    add_tensor(writer, "output_norm.bias", sd["norm_final.bias"].numpy(),
               np_dtype, gguf_dtype)
    add_tensor(writer, "output.weight", sd["lm_head.weight"].numpy(),
               np_dtype, gguf_dtype)

    # ===== Finish =====
    print("[6/6] Writing GGUF file to disk...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    out_size_mb = Path(args.outfile).stat().st_size / (1024 * 1024)
    print(f"\nDone: {args.outfile} ({out_size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Converts an Arden checkpoint to GGUF")
    parser.add_argument("--checkpoint", required=True, help="Path to the .pt file")
    parser.add_argument("--tokenizer", required=True, help="Path to tokenizer.json")
    parser.add_argument("--tokenizer-meta", default=None, help="Path to tokenizer_meta.json (optional; if missing, the ids are read from tokenizer.json)")
    parser.add_argument("--outfile", required=True, help="Output .gguf path")
    parser.add_argument("--ftype", choices=["f32", "f16", "q8_0"], default="f16",
                         help="Output precision (f16 recommended; quantize afterwards with llama-quantize)")
    args = parser.parse_args()

    convert(args)


if __name__ == "__main__":
    main()