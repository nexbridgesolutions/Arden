"""
ARDEN — Entrenamiento del tokenizer ByteLevel (con muestreo, evita OOM)
Copyright 2026 Nex Bridge Solutions LLC — David Ernesto Arriaga Pineda

Version ajustada tras OOM en el primer intento: el corpus completo (23GB)
no cabe en memoria para el diccionario de frecuencias del BpeTrainer en
una maquina de 8GB RAM. Esta version toma una muestra fija de lineas de
CADA shard (balanceada, no solo los primeros archivos) y la escribe a
un archivo temporal de muestra antes de entrenar.

~150,000 lineas por shard x 50 shards ~ una muestra de varios cientos de
MB, suficiente para que el vocabulario BPE de 32k se estabilice sin
acercarse al limite de RAM.

Uso:
    python3 tools/train_tokenizer.py
"""

import sys
import glob
import random
from pathlib import Path

sys.path.insert(0, '/opt/arden')
from core.tokenizer import ArdenTokenizer

CORPUS_DIR      = "/opt/arden/data/arden_corpus_v1"
VOCAB_OUT       = "/opt/arden/data/vocab"
SAMPLE_FILE     = "/opt/arden/data/tokenizer_sample.txt"
VOCAB_SIZE      = 32_000
LINES_PER_SHARD = 3_000   # ajustar a la baja si vuelve a faltar RAM
RANDOM_SEED     = 42


def build_sample(files: list[str]) -> str:
    """Toma una muestra balanceada de lineas de cada shard y la escribe
    a un solo archivo temporal, para no tener que leer los 23GB completos
    durante el entrenamiento del BpeTrainer."""
    random.seed(RANDOM_SEED)
    Path(SAMPLE_FILE).parent.mkdir(parents=True, exist_ok=True)

    total_lines_written = 0
    with open(SAMPLE_FILE, "w", encoding="utf-8") as out:
        for fpath in files:
            print(f"  Muestreando {fpath} ...")
            # Reservoir sampling simple: leemos linea por linea sin cargar
            # el shard completo en memoria de una vez.
            reservoir = []
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                for i, line in enumerate(f):
                    if i < LINES_PER_SHARD:
                        reservoir.append(line)
                    else:
                        j = random.randint(0, i)
                        if j < LINES_PER_SHARD:
                            reservoir[j] = line
            for line in reservoir:
                out.write(line if line.endswith("\n") else line + "\n")
            total_lines_written += len(reservoir)

    size_mb = Path(SAMPLE_FILE).stat().st_size / (1024 * 1024)
    print(f"\nMuestra escrita: {SAMPLE_FILE} ({size_mb:.1f} MB, "
          f"{total_lines_written:,} lineas)")
    return SAMPLE_FILE


def main():
    files = sorted(glob.glob(f"{CORPUS_DIR}/*.txt"))
    if not files:
        raise SystemExit(f"No se encontraron archivos .txt en {CORPUS_DIR}")

    print(f"Archivos de corpus encontrados: {len(files)}")

    sample_path = build_sample(files)

    print(f"\nEntrenando tokenizer ByteLevel (vocab_size={VOCAB_SIZE}) "
          f"sobre la muestra...")
    tok = ArdenTokenizer(vocab_size=VOCAB_SIZE)
    tok.train(files=[sample_path], min_frequency=2, show_progress=True)

    print(f"\nGuardando tokenizer en {VOCAB_OUT}/ ...")
    tok.save(VOCAB_OUT)

    print("\n=== Verificacion inmediata ===")
    test_text = "Once upon a time, in a small village,"
    ids = tok.encode(test_text)
    tokens = [tok.id_to_token(i) for i in ids]
    decoded = tok.decode(ids)

    print(f"Texto original : {test_text!r}")
    print(f"Tokens         : {tokens}")
    print(f"Decode         : {decoded!r}")

    vocab = tok.vocab
    n_with_g = sum(1 for t in vocab if 'Ġ' in t)
    print(f"\nTokens con marcador de espacio (Ġ): {n_with_g} / {len(vocab)}")

    if n_with_g == 0:
        print("\n!!! ALERTA: 0 tokens con Ġ. El pre_tokenizer NO quedo como ByteLevel.")
        print("!!! NO continuar al preprocesamiento del corpus hasta resolver esto.")
        sys.exit(1)

    if decoded.strip() != test_text.strip():
        print(f"\n!!! ALERTA: decode no reconstruye el texto exacto.")
        print(f"!!! Esperado : {test_text!r}")
        print(f"!!! Obtenido : {decoded!r}")
        print("!!! Revisar antes de continuar.")
        sys.exit(1)

    print("\nOK — tokenizer ByteLevel verificado correctamente. Listo para preprocesar corpus.")
    print(f"\n(Puedes borrar {sample_path} si quieres liberar espacio, ya no se necesita)")


if __name__ == "__main__":
    main()