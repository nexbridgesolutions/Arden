#!/usr/bin/env python3
"""
ARDEN — Extraccion y filtrado de corpus para entrenamiento
Copyright 2026 Nex Bridge Solutions LLC - David Ernesto Arriaga Pineda
SPDX-License-Identifier: Arden Community License v1.0

Lee archivos .parquet del corpus_6b (RedPajama), filtra documentos
contaminados con idiomas no-ingles (umbral configurable de % no-ASCII),
y escribe el texto limpio a archivos .txt planos.

IMPORTANTE: este script es SOLO LECTURA sobre los .parquet de entrada.
Nunca modifica, borra ni sobreescribe los archivos originales — solo
escribe archivos NUEVOS en el directorio de salida.

Uso:
    python3 extract_corpus_text.py \
        --input-dir /opt/arden/data/corpus_6b/data \
        --output-dir /opt/arden_15/data/corpus_6b_txt \
        --non-ascii-threshold 5.0
"""

import argparse
import glob
import os
from pathlib import Path

import pandas as pd


def non_ascii_pct(text: str) -> float:
    """Porcentaje de caracteres no-ASCII en un texto. Texto vacio -> 0.0"""
    if not text:
        return 0.0
    non_ascii = sum(1 for c in text if ord(c) > 127)
    return 100.0 * non_ascii / len(text)


def process_file(parquet_path: str, output_dir: Path, threshold: float,
                  shard_index: int) -> dict:
    """
    Procesa un archivo parquet: filtra documentos contaminados y vacios,
    escribe el resto a un .txt plano. Retorna estadisticas del proceso.

    NUNCA escribe ni modifica el parquet de entrada.
    """
    df = pd.read_parquet(parquet_path)

    total_docs = len(df)
    total_chars = df["text"].str.len().fillna(0).sum()

    # Filtro 1: documentos vacios o nulos
    df = df[df["text"].notna() & (df["text"].str.len() > 0)]
    empty_removed = total_docs - len(df)

    # Filtro 2: contaminacion de idioma (umbral de % no-ASCII)
    df = df.copy()
    df["_non_ascii_pct"] = df["text"].apply(non_ascii_pct)
    contaminated_mask = df["_non_ascii_pct"] > threshold
    contaminated_removed = int(contaminated_mask.sum())
    df_clean = df[~contaminated_mask]

    kept_docs = len(df_clean)
    kept_chars = df_clean["text"].str.len().sum()

    # Escribir salida — SOLO archivo nuevo, nunca se toca el parquet original
    output_path = output_dir / f"shard_{shard_index:03d}.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        for text in df_clean["text"]:
            # Normalizar saltos de linea internos para mantener 1 documento = 1 linea
            # (facilita el preprocesamiento posterior por chunks)
            clean_text = text.replace("\n", " ").replace("\r", " ")
            f.write(clean_text + "\n")

    return {
        "source_file": os.path.basename(parquet_path),
        "output_file": str(output_path),
        "total_docs": total_docs,
        "empty_removed": empty_removed,
        "contaminated_removed": contaminated_removed,
        "kept_docs": kept_docs,
        "total_chars": int(total_chars),
        "kept_chars": int(kept_chars),
    }


def main():
    parser = argparse.ArgumentParser(description="Extrae y filtra corpus RedPajama")
    parser.add_argument("--input-dir", required=True,
                         help="Directorio con archivos .parquet (NUNCA se modifica)")
    parser.add_argument("--output-dir", required=True,
                         help="Directorio donde se escriben los .txt filtrados")
    parser.add_argument("--non-ascii-threshold", type=float, default=5.0,
                         help="Umbral %% no-ASCII para considerar un documento contaminado")
    parser.add_argument("--dry-run", action="store_true",
                         help="Solo muestra estadisticas, no escribe ningun archivo")
    args = parser.parse_args()

    input_files = sorted(glob.glob(os.path.join(args.input_dir, "*.parquet")))
    if not input_files:
        raise SystemExit(f"No se encontraron archivos .parquet en {args.input_dir}")

    output_dir = Path(args.output_dir)
    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Encontrados {len(input_files)} archivos .parquet en {args.input_dir}")
    print(f"Umbral de contaminacion: {args.non_ascii_threshold}% no-ASCII")
    print(f"Modo: {'DRY RUN (no se escribe nada)' if args.dry_run else 'ESCRITURA REAL'}")
    print()

    total_stats = {
        "total_docs": 0, "empty_removed": 0, "contaminated_removed": 0,
        "kept_docs": 0, "total_chars": 0, "kept_chars": 0,
    }

    for i, path in enumerate(input_files):
        if args.dry_run:
            df = pd.read_parquet(path)
            total = len(df)
            chars = df["text"].str.len().fillna(0).sum()
            contam = (df["text"].fillna("").apply(non_ascii_pct) > args.non_ascii_threshold).sum()
            print(f"[{i+1}/{len(input_files)}] {os.path.basename(path)}: "
                  f"{total:,} docs, {contam:,} contaminados (dry-run, nada escrito)")
            continue

        stats = process_file(path, output_dir, args.non_ascii_threshold, i)
        for k in total_stats:
            total_stats[k] += stats[k]

        pct_kept = 100 * stats["kept_chars"] / max(stats["total_chars"], 1)
        print(f"[{i+1}/{len(input_files)}] {stats['source_file']}: "
              f"{stats['kept_docs']:,}/{stats['total_docs']:,} docs conservados "
              f"({pct_kept:.1f}% de caracteres) -> {stats['output_file']}")

    if not args.dry_run:
        print()
        print("=" * 60)
        print("RESUMEN TOTAL")
        print("=" * 60)
        print(f"Documentos totales:        {total_stats['total_docs']:,}")
        print(f"Removidos (vacios):        {total_stats['empty_removed']:,}")
        print(f"Removidos (contaminados):  {total_stats['contaminated_removed']:,}")
        print(f"Conservados:               {total_stats['kept_docs']:,}")
        print(f"Caracteres totales:        {total_stats['total_chars']:,}")
        print(f"Caracteres conservados:    {total_stats['kept_chars']:,} "
              f"({100*total_stats['kept_chars']/max(total_stats['total_chars'],1):.2f}%)")
        print()
        print(f"Archivos .parquet ORIGINALES: intactos, sin modificar, en {args.input_dir}")
        print(f"Archivos .txt NUEVOS escritos en: {args.output_dir}")


if __name__ == "__main__":
    main()