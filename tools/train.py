"""ARDEN 1.0 - Entrenamiento DDP (2x T4, fp16) sobre train.bin empaquetado en bloques de 512."""
import argparse, math, os, sys, time, shutil
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
import numpy as np
import torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.config import ArdenConfig
from core.model import ArdenModel

BLOCK = 512


class Blocks:
    def __init__(self, path):
        self.mm = np.memmap(path, dtype=np.uint16, mode="r")
        self.n = len(self.mm) // BLOCK
        self._perm = {}

    def perm(self, e):
        if e not in self._perm:
            if len(self._perm) >= 2:
                self._perm.clear()
            self._perm[e] = np.random.default_rng(1000 + e).permutation(self.n)
        return self._perm[e]

    def get(self, gidx, shuffle=True):
        out = np.empty((len(gidx), BLOCK), dtype=np.int64)
        for i, g in enumerate(gidx):
            e, j = divmod(int(g), self.n)
            b = self.perm(e)[j] if shuffle else j
            out[i] = self.mm[b * BLOCK:(b + 1) * BLOCK]
        return torch.from_numpy(out)


def lr_at(step, a, total):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    if step >= total:
        return a.min_lr
    p = (step - a.warmup) / max(1, total - a.warmup)
    return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * p))


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=None)
    p.add_argument("--ckpt-dir", default="ckpt")
    p.add_argument("--resume", default=None, help="ruta a un checkpoint last.pt")
    p.add_argument("--epochs", type=float, default=2.31)
    p.add_argument("--global-seqs", type=int, default=512, help="secuencias de 512 por paso (512 = 262k tokens)")
    p.add_argument("--micro-bs", type=int, default=8, help="secuencias por GPU y microlote")
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--min-lr", type=float, default=4e-5)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--grad-ckpt", action="store_true", help="activa checkpoint por capa (ahorra VRAM, ~30% mas lento)")
    p.add_argument("--save-minutes", type=float, default=60)
    p.add_argument("--time-limit-hours", type=float, default=10.5)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-blocks", type=int, default=256)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--smoke", type=int, default=0)
    return p.parse_args()


def main():
    a = parse()
    rank = int(os.environ.get("RANK", 0)); world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local); dev = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    def log(m):
        if rank == 0: print(m, flush=True)

    data_dir = a.data_dir or "context/data/bin"
    train, val = Blocks(f"{data_dir}/train.bin"), Blocks(f"{data_dir}/val.bin")

    cfg = ArdenConfig().model
    assert cfg.max_seq_len == BLOCK and cfg.vocab_size == 32000, "config distinta a la esperada"
    cfg.dropout = cfg.attention_dropout = cfg.ffn_dropout = a.dropout
    torch.manual_seed(42)
    model = ArdenModel(cfg)
    assert hasattr(model, "use_checkpoint"), "Aplica el parche de core/model.py (use_checkpoint)"
    model.use_checkpoint = a.grad_ckpt
    model.to(dev)
    n_params = model.num_parameters()

    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, a.beta2), eps=1e-8, fused=True)
    scaler = torch.amp.GradScaler("cuda")

    ck_dir = Path(a.ckpt_dir); ck_dir.mkdir(parents=True, exist_ok=True)
    step = 0
    rp = Path(a.resume) if a.resume else ck_dir / "last.pt"
    if rp.exists() and not a.smoke:
        ck = torch.load(rp, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        step = ck["step"]; del ck
        log(f"Reanudado desde {rp} en el paso {step}")
    else:
        log("Sin checkpoint: empiezo desde cero")

    G, mb = a.global_seqs, a.micro_bs
    per_micro = mb * world
    assert G % per_micro == 0, f"global-seqs ({G}) debe ser multiplo de micro-bs*GPUs ({per_micro})"
    accum = G // per_micro
    total = a.smoke or math.ceil(a.epochs * train.n / G)
    ddp = DDP(model, device_ids=[local], gradient_as_bucket_view=True) if world > 1 else model
    log("=" * 60)
    log(f"ARDEN train_ddp | params {n_params:,} ({n_params/1e6:.1f}M) | GPUs {world} | data {data_dir}")
    log(f"bloques train {train.n:,} | pasos totales {total:,} | batch {G}x{BLOCK}={G*BLOCK:,} tok | accum {accum} | micro {mb}/GPU")
    log(f"epocas {total*G/train.n:.2f} | tokens procesados {total*G*BLOCK/1e9:.2f}B | grad-ckpt {a.grad_ckpt} | dropout {a.dropout}")
    log("=" * 60)

    def evaluate():
        model.eval(); tot = torch.zeros(2, device=dev)
        nb = a.eval_blocks // (mb * world) * (mb * world)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for s in range(0, nb, per_micro):
                idx = np.arange(s + rank * mb, s + rank * mb + mb)
                x = val.get(idx, shuffle=False).to(dev)
                tot[0] += model(input_ids=x, labels=x)["loss"].float(); tot[1] += 1
        if world > 1: dist.all_reduce(tot)
        model.train()
        return (tot[0] / tot[1]).item()

    def save():
        if rank == 0:
            free = shutil.disk_usage(ck_dir).free
            if free < 8e9:
                print(f"AVISO: solo {free/1e9:.1f} GB libres, no guardo"); return
            tmp = ck_dir / "last.pt.tmp"
            torch.save({"step": step, "model": model.state_dict(), "opt": opt.state_dict(),
                        "scaler": scaler.state_dict()}, tmp)
            os.replace(tmp, ck_dir / "last.pt")
            print(f"Checkpoint guardado (paso {step})", flush=True)
        if world > 1: dist.barrier()

    model.train(); opt.zero_grad(set_to_none=True)
    t_start = t_log = t_save = time.time(); start_step = step
    loss_acc = torch.zeros((), device=dev); n_acc = 0; gn = torch.zeros(())
    best = float("inf")

    while step < total:
        lr = lr_at(step, a, total)
        for g in opt.param_groups: g["lr"] = lr
        for mi in range(accum):
            base = step * G + mi * per_micro + rank * mb
            x = train.get(np.arange(base, base + mb)).to(dev, non_blocking=True)
            ctx = ddp.no_sync() if (world > 1 and mi < accum - 1) else nullcontext()
            with ctx:
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = ddp(input_ids=x, labels=x)["loss"] / accum
                scaler.scale(loss).backward()
            loss_acc += loss.detach()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        step += 1; n_acc += 1

        if step % a.log_interval == 0 or step == total:
            la = loss_acc / n_acc
            if world > 1: dist.all_reduce(la); la /= world
            now = time.time(); dt = now - t_log
            tps = n_acc * G * BLOCK / dt
            eta = (total - step) * dt / n_acc / 3600
            log(f"step {step:>6}/{total} | loss {la.item():.4f} | ppl {math.exp(min(la.item(), 20)):.1f} | lr {lr:.2e} | "
                f"gn {float(gn):.2f} | scale {scaler.get_scale():.0f} | {tps:,.0f} tok/s | "
                f"VRAM pico {torch.cuda.max_memory_allocated()/1e9:.1f}GB | ETA {eta:.1f}h")
            loss_acc.zero_(); n_acc = 0; t_log = now

        if a.smoke:
            continue
        if step % a.eval_interval == 0:
            v = evaluate(); best = min(best, v)
            log(f"  VAL loss {v:.4f} | ppl {math.exp(min(v, 20)):.1f} | mejor {best:.4f}")
        over = (time.time() - t_start) > a.time_limit_hours * 3600
        due = over or (time.time() - t_save) > a.save_minutes * 60
        if world > 1:
            fl = torch.tensor([int(over), int(due)], device=dev); dist.broadcast(fl, 0)
            over, due = bool(fl[0]), bool(fl[1])
        if due:
            save(); t_save = time.time()
            if over:
                log("Limite de tiempo alcanzado: salgo limpio. Relanza el mismo comando para continuar.")
                break

    if not a.smoke and step >= total:
        v = evaluate(); log(f"  VAL final {v:.4f}")
        save()
        if rank == 0:
            torch.save({"model": {k: t.half() for k, t in model.state_dict().items()}, "val_loss": v},
                       ck_dir / "arden_1_0_final_fp16.pt")
        log("Entrenamiento completo")
    elif a.smoke:
        el = time.time() - t_start
        log(f"SMOKE OK | pico {torch.cuda.max_memory_allocated()/1e9:.1f} GB | "
            f"{(step-start_step)*G*BLOCK/el:,.0f} tok/s medio")
    if world > 1: dist.destroy_process_group()


if __name__ == "__main__":
    main()
