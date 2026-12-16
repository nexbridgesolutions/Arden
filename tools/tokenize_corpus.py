"""ARDEN 1.0 - Tokenizacion a .bin (uint16) con balance exacto por idioma."""
import argparse, json, time
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

EOS = 3
LANGS = ["en", "es", "pt", "fr"]


def tokenize(a):
    tok = Tokenizer.from_file(a.tok)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for lang in a.langs:
        binf = open(out / f"{lang}.bin", "wb")
        lens, buf, chars, t0, stop = [], [], 0, time.time(), False

        def flush():
            for e in tok.encode_batch(buf):
                ids = e.ids + [EOS]
                np.asarray(ids, dtype=np.uint16).tofile(binf)
                lens.append(len(ids))
            buf.clear()

        for part in sorted((Path(a.raw) / lang).glob("part_*.jsonl")):
            with open(part, encoding="utf-8") as f:
                for line in f:
                    t = json.loads(line)["text"]
                    buf.append(t); chars += len(t)
                    if len(buf) >= 2000:
                        flush()
                        if len(lens) % 100_000 < 2000:
                            print(f"[{lang}] {len(lens):,} docs | {sum(lens)/1e6:.0f}M tokens | {(time.time()-t0)/60:.1f} min", flush=True)
                    if a.limit_mb and chars >= a.limit_mb * 1e6:
                        stop = True; break
            if stop: break
        if buf: flush()
        binf.close()
        lens = np.asarray(lens, dtype=np.uint32)
        np.save(out / f"{lang}_lens.npy", lens)
        print(f"[{lang}] LISTO: {len(lens):,} docs | {int(lens.sum()):,} tokens | {chars/lens.sum():.2f} car/token | {(time.time()-t0)/60:.1f} min", flush=True)


def build(a):
    out = Path(a.out)
    rng = np.random.default_rng(1234)
    lens, perm, mm = {}, {}, {}
    for l in LANGS:
        lens[l] = np.load(out / f"{l}_lens.npy").astype(np.int64)
        perm[l] = rng.permutation(len(lens[l]))
        mm[l] = np.memmap(out / f"{l}.bin", dtype=np.uint16, mode="r")
    totals = {l: int(lens[l].sum()) for l in LANGS}
    val_t = int(a.val_mtokens * 1e6)
    target = min(totals.values()) - val_t
    print("tokens por idioma:", totals, "| tope de entrenamiento por idioma:", target)

    sel_train, sel_val = [], []
    for i, l in enumerate(LANGS):
        cs = np.cumsum(lens[l][perm[l]])
        nv = int(np.searchsorted(cs, val_t, side="right"))
        rest = perm[l][nv:]
        ct = np.cumsum(lens[l][rest])
        nt = int(np.searchsorted(ct, target, side="right"))
        sel_val += [(i, int(d)) for d in perm[l][:nv]]
        sel_train += [(i, int(d)) for d in rest[:nt]]
        print(f"[{l}] val {int(cs[nv-1])/1e6:.2f}M | train {int(ct[nt-1])/1e6:.1f}M tokens")

    starts = {l: np.cumsum(lens[l]) - lens[l] for l in LANGS}
    for name, sel in (("train", sel_train), ("val", sel_val)):
        order = rng.permutation(len(sel)); n = 0
        with open(out / f"{name}.bin", "wb") as f:
            for k in order:
                i, d = sel[k]; l = LANGS[i]
                s = starts[l][d]
                mm[l][s:s + lens[l][d]].tofile(f); n += int(lens[l][d])
        print(f"{name}.bin: {n:,} tokens ({n*2/1e9:.2f} GB)")
        if name == "train":
            print(f"epocas para 20 tokens/parametro con 299.2M: {20*299.2e6/n:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tokenize", "build"])
    ap.add_argument("--raw", default="context/data/raw/wiki")
    ap.add_argument("--out", default="context/data/bin")
    ap.add_argument("--tok", default="context/data/vocab/tokenizer.json")
    ap.add_argument("--langs", nargs="+", default=LANGS)
    ap.add_argument("--limit-mb", type=float, default=0, help="solo pruebas")
    ap.add_argument("--val-mtokens", type=float, default=5.0)
    a = ap.parse_args()
    tokenize(a) if a.cmd == "tokenize" else build(a)