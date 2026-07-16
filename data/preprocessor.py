"""
ARDEN — Data Preprocessor (streaming + progreso porcentual)
Copyright 2026 Nex Bridge Solutions LLC — David Ernesto Arriaga Pineda
SPDX-License-Identifier: Arden Community License v1.0

CAMBIOS vs version streaming anterior:
  - Calcula tamano total (bytes) de todos los shards ANTES de procesar,
    para poder reportar % de avance real basado en bytes leidos.
  - Imprime una linea de progreso cada N lineas procesadas (configurable),
    con: shard actual, % global, velocidad (chunks/seg), ETA estimado.
  - Todo lo demas (streaming a disco, split por chunk, memoria constante)
    permanece igual.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import List, Optional
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.tokenizer import ArdenTokenizer
from core.config import ArdenConfig


class ArdenPreprocessor:
    def __init__(
        self,
        config: ArdenConfig,
        corpus_glob_pattern: str = "shard_*.txt",
        progress_every_bytes: int = 200_000_000,  # reporta cada ~200MB leidos
    ):
        self.config = config
        self.data_cfg = config.data
        self.model_cfg = config.model
        self.corpus_pattern = corpus_glob_pattern
        self.progress_every_bytes = progress_every_bytes

        self.raw_dir = Path(self.data_cfg.data_dir)
        self.processed_dir = Path(self.data_cfg.processed_dir)
        self.vocab_dir = Path(self.data_cfg.vocab_dir)

        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.vocab_dir.mkdir(parents=True, exist_ok=True)

        self.tokenizer: Optional[ArdenTokenizer] = None

    def _find_corpus_files(self) -> List[Path]:
        return sorted(self.raw_dir.glob(self.corpus_pattern))

    @staticmethod
    def _iter_lines_as_text(path: Path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                text = line.rstrip("\n")
                if text:
                    yield text

    def prepare_tokenizer(self) -> ArdenTokenizer:
        tok_path = self.vocab_dir / "tokenizer.json"

        if tok_path.exists():
            print("Loading existing tokenizer...")
            self.tokenizer = ArdenTokenizer.load(self.vocab_dir)
            print(f"  Loaded — vocab size: {len(self.tokenizer):,}")
            return self.tokenizer

        print("Training tokenizer from corpus...")
        self.tokenizer = ArdenTokenizer(vocab_size=self.model_cfg.vocab_size)

        corpus_files = self._find_corpus_files()
        if not corpus_files:
            raise FileNotFoundError(
                f"No files matching '{self.corpus_pattern}' found in {self.raw_dir}"
            )

        print(f"  Found {len(corpus_files)} corpus files:")
        for f in corpus_files:
            print(f"    {f.name}")

        def text_iterator():
            for path in corpus_files:
                yield from self._iter_lines_as_text(path)

        self.tokenizer.train_from_iterator(text_iterator(), min_frequency=2)
        self.tokenizer.save(self.vocab_dir)
        print(f"  Tokenizer saved to {self.vocab_dir}")
        print(f"  Vocab size: {len(self.tokenizer):,}")
        return self.tokenizer

    def process(self) -> None:
        assert self.tokenizer is not None, "Call prepare_tokenizer() first"

        corpus_files = self._find_corpus_files()
        if not corpus_files:
            raise FileNotFoundError(f"No files matching '{self.corpus_pattern}' in {self.raw_dir}")

        # ── NUEVO: tamano total para % de avance real ─────────────────
        file_sizes = [f.stat().st_size for f in corpus_files]
        total_bytes = sum(file_sizes)
        print(f"\nTamano total del corpus: {total_bytes / (1024**3):.2f} GB en {len(corpus_files)} archivos")

        random.seed(self.config.training.seed)
        max_len = self.model_cfg.max_seq_len
        pad_id = self.tokenizer.pad_id

        train_path = self.processed_dir / "train.jsonl"
        val_path = self.processed_dir / "val.jsonl"
        test_path = self.processed_dir / "test.jsonl"

        counts = {"train": 0, "val": 0, "test": 0}

        bytes_done = 0          # NUEVO: acumulador global de bytes procesados
        bytes_since_report = 0  # NUEVO: para decidir cuando imprimir progreso
        start_time = time.time()  # NUEVO: para velocidad y ETA
        total_chunks_global = 0   # NUEVO

        print(f"\nProcessing {len(corpus_files)} corpus files (streaming, low RAM)...\n")

        with open(train_path, "w", encoding="utf-8") as f_train, \
             open(val_path, "w", encoding="utf-8") as f_val, \
             open(test_path, "w", encoding="utf-8") as f_test:

            out_files = {"train": f_train, "val": f_val, "test": f_test}

            for file_idx, path in enumerate(corpus_files):
                file_size = file_sizes[file_idx]
                n_chunks_this_file = 0
                buffer: List[int] = []

                with open(path, "r", encoding="utf-8") as fh:
                    for line in fh:
                        # NUEVO: medir bytes reales de esta linea (encode utf-8)
                        line_bytes = len(line.encode("utf-8"))
                        bytes_done += line_bytes
                        bytes_since_report += line_bytes

                        text = line.rstrip("\n")
                        if not text:
                            continue

                        ids = self.tokenizer.encode(text, add_special_tokens=True, truncation=False)
                        buffer.extend(ids)

                        while len(buffer) >= max_len:
                            chunk = buffer[:max_len]
                            buffer = buffer[max_len:]
                            self._write_chunk(chunk, out_files, counts)
                            n_chunks_this_file += 1
                            total_chunks_global += 1

                        # ── NUEVO: reporte de progreso ──────────────────
                        if bytes_since_report >= self.progress_every_bytes:
                            self._report_progress(
                                file_idx, len(corpus_files), path.name,
                                bytes_done, total_bytes, start_time,
                                total_chunks_global,
                            )
                            bytes_since_report = 0

                if len(buffer) >= self.data_cfg.min_length:
                    chunk = buffer + [pad_id] * (max_len - len(buffer))
                    self._write_chunk(chunk[:max_len], out_files, counts)
                    n_chunks_this_file += 1
                    total_chunks_global += 1

                print(f"  [{file_idx+1}/{len(corpus_files)}] {path.name}: {n_chunks_this_file:,} chunks")

        elapsed = time.time() - start_time
        total = sum(counts.values())
        print(f"\nCompletado en {elapsed/60:.1f} minutos")
        print(f"Total chunks: {total:,}")
        print(f"  Train : {counts['train']:,} ({100*counts['train']/max(total,1):.1f}%)")
        print(f"  Val   : {counts['val']:,} ({100*counts['val']/max(total,1):.1f}%)")
        print(f"  Test  : {counts['test']:,} ({100*counts['test']/max(total,1):.1f}%)")

        for name, path in [("train", train_path), ("val", val_path), ("test", test_path)]:
            size = path.stat().st_size / (1024 ** 2)
            print(f"  Saved {path.name}: {counts[name]:,} chunks ({size:.1f} MB)")

        print(f"\nSaved to {self.processed_dir}")

    # ── NUEVO: reporte de progreso porcentual ─────────────────────────
    def _report_progress(
        self, file_idx: int, total_files: int, current_filename: str,
        bytes_done: int, total_bytes: int, start_time: float,
        total_chunks: int,
    ) -> None:
        pct = 100.0 * bytes_done / max(total_bytes, 1)
        elapsed = time.time() - start_time
        speed_mb_s = (bytes_done / (1024 ** 2)) / max(elapsed, 0.001)

        if bytes_done > 0:
            eta_seconds = (total_bytes - bytes_done) / max(bytes_done / max(elapsed, 0.001), 1)
            eta_min = eta_seconds / 60
        else:
            eta_min = float("inf")

        print(
            f"  [{file_idx+1}/{total_files}] {current_filename} | "
            f"Progreso global: {pct:5.1f}% | "
            f"Chunks: {total_chunks:,} | "
            f"Velocidad: {speed_mb_s:.1f} MB/s | "
            f"ETA: {eta_min:.1f} min"
        )

    def _write_chunk(self, chunk: List[int], out_files: dict, counts: dict) -> None:
        r = random.random()
        if r < self.data_cfg.train_split:
            split = "train"
        elif r < self.data_cfg.train_split + self.data_cfg.val_split:
            split = "val"
        else:
            split = "test"

        out_files[split].write(json.dumps({"input_ids": chunk}) + "\n")
        counts[split] += 1

    def run(self) -> None:
        print("=" * 60)
        print("  ARDEN — Data Preprocessor (streaming + progreso)")
        print("=" * 60)
        self.prepare_tokenizer()
        self.process()
        print("\nPreprocessing complete.")


if __name__ == "__main__":
    from core.config import ArdenConfig
    cfg = ArdenConfig()
    preprocessor = ArdenPreprocessor(cfg)
    preprocessor.run()