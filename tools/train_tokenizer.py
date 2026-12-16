"""ARDEN 1.0 - 32k ByteLevel BPE tokenizer (en/es/pt/fr, equal sample per language)."""
import argparse, hashlib, json
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers

SPECIAL = ["<PAD>", "<UNK>", "<BOS>", "<EOS>", "<MASK>", "<USER>", "<ASSISTANT>", "<SYSTEM>"]

def h(doc_id):
    return int(hashlib.md5(str(doc_id).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF

def sample_docs(root, langs, mb_per_lang):
    for lang in langs:
        d = Path(root) / lang
        total = int((d / "DONE").read_text().split("bytes=")[1].split()[0])
        p = min(1.0, mb_per_lang * 1e6 / total)
        n = 0
        for part in sorted(d.glob("part_*.jsonl")):
            with open(part, encoding="utf-8") as f:
                for line in f:
                    doc = json.loads(line)
                    if h(doc["id"] + "x") < p:      # different salt from the one used for download sampling
                        n += len(doc["text"]); yield doc["text"]
        print(f"[{lang}] sample: {n/1e6:.0f} M characters", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="context/data/raw/wiki")
    ap.add_argument("--out", default="context/data/vocab")
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--mb-per-lang", type=float, default=150)
    a = ap.parse_args()

    tok = Tokenizer(models.BPE(unk_token="<UNK>"))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=a.vocab, special_tokens=SPECIAL, min_frequency=2,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
    tok.train_from_iterator(sample_docs(a.raw, ["en", "es", "pt", "fr"], a.mb_per_lang), trainer=trainer)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    tok.save(str(Path(a.out) / "tokenizer.json"))
    print("vocab:", tok.get_vocab_size(), "| special ids:", [tok.token_to_id(s) for s in SPECIAL])