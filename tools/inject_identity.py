"""
ARDEN — Inyectar shard de identidad al corpus preprocesado existente
Copyright 2026 Nex Bridge Solutions LLC

Preprocesa SOLO el shard_identity.txt y lo agrega al train.jsonl existente.
No toca val.jsonl ni test.jsonl — la identidad solo va al split de entrenamiento.

Uso:
    python3 tools/inject_identity.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, '/opt/arden')
from core.tokenizer import ArdenTokenizer
from core.config import ArdenConfig

IDENTITY_SHARD  = "/opt/arden/data/arden_corpus_v1/shard_identity.txt"
TRAIN_JSONL     = "/opt/arden/data/processed/train.jsonl"
VOCAB_DIR       = "/opt/arden/data/vocab"


def main():
    cfg = ArdenConfig()
    max_len = cfg.model.max_seq_len

    print("Cargando tokenizer...")
    tok = ArdenTokenizer.load(VOCAB_DIR)
    print(f"  Vocab size: {len(tok):,}")

    # Verificar que el tokenizer es ByteLevel
    vocab = tok.vocab
    n_with_g = sum(1 for t in vocab if 'Ġ' in t)
    if n_with_g == 0:
        raise SystemExit("ERROR: el tokenizer no tiene tokens con Ġ — no es ByteLevel. Abortando.")
    print(f"  Tokens con Ġ: {n_with_g:,} / {len(tok):,} ✓")

    print(f"\nPreprocesando {IDENTITY_SHARD}...")
    chunks_written = 0
    buffer = []

    with open(IDENTITY_SHARD, "r", encoding="utf-8") as f_in, \
         open(TRAIN_JSONL, "a", encoding="utf-8") as f_out:  # 'a' = append, no sobreescribe

        for line in f_in:
            text = line.rstrip("\n")
            if not text:
                continue

            ids = tok.encode(text, add_special_tokens=True, truncation=False)
            buffer.extend(ids)

            while len(buffer) >= max_len:
                chunk = buffer[:max_len]
                buffer = buffer[max_len:]
                f_out.write(json.dumps({"input_ids": chunk}) + "\n")
                chunks_written += 1

        # Ultimo fragmento si queda algo en el buffer
        if len(buffer) >= 32:  # minimo razonable
            chunk = buffer + [tok.pad_id] * (max_len - len(buffer))
            f_out.write(json.dumps({"input_ids": chunk[:max_len]}) + "\n")
            chunks_written += 1

    print(f"\nChunks de identidad agregados a train.jsonl: {chunks_written:,}")
    print(f"Archivo: {TRAIN_JSONL}")

    # Verificar total de lineas en train.jsonl
    total = sum(1 for _ in open(TRAIN_JSONL, "r", encoding="utf-8"))
    print(f"Total chunks en train.jsonl ahora: {total:,}")
    print("\nOK — identidad inyectada correctamente.")


if __name__ == "__main__":
    main()