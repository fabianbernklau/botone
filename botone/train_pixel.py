"""Phase 2: Pixel-Bot trainieren (Bild -> Aktion), ausgelegt auf eine 8-GB-GPU.

Eingabe pro Beispiel: die letzten ``--seq`` gespeicherten Frames (Gesamtbild + Zoom auf die
Bildmitte), dazu HUD-Wissen (HP, Waffe, Munition, ...) und die eigene letzte Aktion.
Ausgabe: Mausbewegung (yaw/pitch als Klassen), Tasten. Hilfsaufgaben: Ist ein Gegner
sichtbar, und wo liegt er relativ zum Fadenkreuz? Das hilft dem Netz, Gegner zu finden.

Beispiele (aus dem Repo-Root, nach ``python -m botone.preprocess``):

    python -m botone.train_pixel                    # Standard: 10 Epochen
    python -m botone.train_pixel --epochs 1 --limit 2000 --device cpu   # Schnelltest

Checkpoints und Kurven landen in ``data/models/<name>/``.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from botone.combat import BUTTONS
from botone.frames import STATE

# Klassengrenzen für die Mausbewegung pro gespeichertem Frame (Grad), fein um 0
EDGES = np.array([0.05, 0.15, 0.3, 0.5, 0.8, 1.2, 1.8, 2.7, 4.0, 6.0, 9.0, 14.0, 20.0])
EDGES = np.concatenate([-EDGES[::-1], EDGES])  # 26 Grenzen -> 27 Klassen
N_BINS = len(EDGES) + 1
N_WEAPONS = 9
STATE_NUM = [c for c in STATE if c != "weapon_class"]
STATE_SCALE = {"health": 100, "ammo_clip": 30, "speed_fwd": 250, "speed_side": 250}
PREV = ["dyaw", "dpitch"] + BUTTONS


def to_bin(x):
    return np.digitize(np.clip(x, -30, 30), EDGES)


class Clips:
    """Alle Frames im RAM (bzw. per memmap). 0.1K Dust II: ca. 3,2 GB."""

    def __init__(self, root, index, mmap=True):
        mode = "r" if mmap else None
        self.full = {f: np.load(root / "clips" / f"{f}.npy", mmap_mode=mode) for f in index.file.unique()}
        crop = root / "clips" / f"{index.file.iloc[0]}.crop.npy"
        self.crop = ({f: np.load(root / "clips" / f"{f}.crop.npy", mmap_mode=mode) for f in index.file.unique()}
                     if crop.exists() else None)


def windows(index, seq, step):
    """Zeilen, vor denen ``seq-1`` lückenlose Frames desselben Clips liegen."""
    same = (index.file.eq(index.file.shift()) & index.frame_idx.eq(index.frame_idx.shift() + step)).to_numpy()
    run = np.zeros(len(index), dtype=np.int32)
    for i in range(1, len(index)):
        run[i] = run[i - 1] + 1 if same[i] else 0
    return np.flatnonzero(run >= seq - 1 + 1)  # +1: Vorgänger-Aktion muss existieren


class Windows(torch.utils.data.Dataset):
    def __init__(self, index, clips, ends, seq):
        self.index, self.clips, self.ends, self.seq = index, clips, ends, seq
        ix = index
        self.file = ix.file.to_numpy()
        self.row = ix.row.to_numpy()
        self.state = np.stack([ix[c].fillna(0).to_numpy(float) / STATE_SCALE.get(c, 1) for c in STATE_NUM], 1)
        self.weapon = ix.weapon_class.fillna(0).to_numpy(np.int64)
        self.prev = np.stack([ix[c].to_numpy(float) for c in PREV], 1).astype(np.float32)
        self.prev[:, :2] = np.sign(self.prev[:, :2]) * np.log1p(np.abs(self.prev[:, :2]))
        self.yaw_bin, self.pitch_bin = to_bin(ix.dyaw.to_numpy()), to_bin(ix.dpitch.to_numpy())
        self.buttons = ix[BUTTONS].to_numpy(np.float32)
        self.visible = ix.enemy_visible.to_numpy(np.float32)
        err = np.stack([ix.yaw_err.to_numpy(float), ix.pitch_err.to_numpy(float)], 1)
        self.err = np.nan_to_num(np.sign(err) * np.log1p(np.abs(err))).astype(np.float32)

    def __len__(self):
        return len(self.ends)

    def __getitem__(self, k):
        i = self.ends[k]
        f, r = self.file[i], self.row[i]
        full = np.array(self.clips.full[f][r - self.seq + 1:r + 1])  # Kopie: memmap ist schreibgeschützt
        out = {
            "full": torch.from_numpy(full),  # [T, H, W, 3] uint8
            "state": torch.tensor(self.state[i], dtype=torch.float32),
            "weapon": torch.tensor(self.weapon[i]),
            "prev": torch.from_numpy(self.prev[i - 1]),  # Aktion, die zu Frame i geführt hat
            "yaw": torch.tensor(self.yaw_bin[i]), "pitch": torch.tensor(self.pitch_bin[i]),
            "buttons": torch.from_numpy(self.buttons[i]),
            "visible": torch.tensor(self.visible[i]), "err": torch.from_numpy(self.err[i]),
        }
        if self.clips.crop is not None:
            out["crop"] = torch.from_numpy(np.array(self.clips.crop[f][r - self.seq + 1:r + 1]))
        return out


def conv_net(width):
    def block(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, 2, 1, bias=False), nn.BatchNorm2d(cout), nn.SiLU(),
                             nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.SiLU())
    return nn.Sequential(block(3, width), block(width, 2 * width), block(2 * width, 4 * width),
                         block(4 * width, 8 * width), nn.AdaptiveAvgPool2d(1), nn.Flatten())


class PixelBot(nn.Module):
    def __init__(self, width=32, hidden=384, use_crop=True):
        super().__init__()
        self.use_crop = use_crop
        self.full = conv_net(width)
        self.crop = conv_net(width) if use_crop else None
        feat = 8 * width * (2 if use_crop else 1)
        self.frame = nn.Sequential(nn.Linear(feat, hidden), nn.SiLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.weapon = nn.Embedding(N_WEAPONS, 16)
        self.ctx = nn.Sequential(nn.Linear(hidden + 16 + len(STATE_NUM) + len(PREV), hidden), nn.SiLU())
        self.yaw = nn.Linear(hidden, N_BINS)
        self.pitch = nn.Linear(hidden, N_BINS)
        self.buttons = nn.Linear(hidden, len(BUTTONS))
        self.visible = nn.Linear(hidden, 1)
        self.err = nn.Linear(hidden, 2)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def encode(self, net, x):
        b, t = x.shape[:2]
        x = x.flatten(0, 1).permute(0, 3, 1, 2).float()
        return net((x - self.mean) / self.std).view(b, t, -1)

    def forward(self, batch):
        z = self.encode(self.full, batch["full"])
        if self.use_crop:
            z = torch.cat([z, self.encode(self.crop, batch["crop"])], -1)
        h, _ = self.gru(self.frame(z))
        h = self.ctx(torch.cat([h[:, -1], self.weapon(batch["weapon"]), batch["state"], batch["prev"]], -1))
        return {"yaw": self.yaw(h), "pitch": self.pitch(h), "buttons": self.buttons(h),
                "visible": self.visible(h).squeeze(-1), "err": self.err(h)}


def losses(out, batch, aux_weight):
    vis = batch["visible"]
    err = (F.smooth_l1_loss(out["err"], batch["err"], reduction="none").sum(-1) * vis).sum() / vis.sum().clamp(min=1)
    parts = {
        "yaw": F.cross_entropy(out["yaw"], batch["yaw"]),
        "pitch": F.cross_entropy(out["pitch"], batch["pitch"]),
        "buttons": F.binary_cross_entropy_with_logits(out["buttons"], batch["buttons"]),
        "visible": F.binary_cross_entropy_with_logits(out["visible"], vis),
        "err": err,
    }
    total = parts["yaw"] + parts["pitch"] + 2 * parts["buttons"] + aux_weight * (parts["visible"] + parts["err"])
    return total, {k: v.item() for k, v in parts.items()}


@torch.no_grad()
def evaluate(model, loader, device, centers, amp):
    """Kennzahlen wie in Phase 1: Feuern, Mausfehler (Grad) gegen 'wiederholen' und 'nichts tun'."""
    from sklearn.metrics import roc_auc_score

    model.eval()
    rows = {k: [] for k in ["p_fire", "fire", "p_yaw", "yaw", "rep_yaw", "p_vis", "vis"]}
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out = model(batch)
        rows["p_fire"].append(torch.sigmoid(out["buttons"][:, 0].float()).cpu())
        rows["fire"].append(batch["buttons"][:, 0].cpu())
        rows["p_yaw"].append((out["yaw"].float().softmax(-1) @ centers).cpu())
        rows["yaw"].append(centers[batch["yaw"]].cpu())
        prev = batch["prev"][:, 0].cpu()
        rows["rep_yaw"].append(torch.sign(prev) * torch.expm1(prev.abs()))
        rows["p_vis"].append(torch.sigmoid(out["visible"].float()).cpu())
        rows["vis"].append(batch["visible"].cpu())
    r = {k: torch.cat(v).numpy() for k, v in rows.items()}
    model.train()
    mae = lambda q: float(np.mean(np.abs(r["yaw"] - q)))
    return {"fire_auc": float(roc_auc_score(r["fire"], r["p_fire"])),
            "visible_auc": float(roc_auc_score(r["vis"], r["p_vis"])),
            "yaw_mae": mae(r["p_yaw"]), "yaw_mae_repeat": mae(r["rep_yaw"]), "yaw_mae_zero": mae(0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/phase2/0.1k_de_dust2_128x72_16fps")
    ap.add_argument("--name", default="pixelbot")
    ap.add_argument("--seq", type=int, default=8, help="Frames Kontext (8 bei 16 FPS = 0,5 s)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--width", type=int, default=32, help="Kanäle der ersten CNN-Schicht")
    ap.add_argument("--aux", type=float, default=0.5, help="Gewicht der Hilfsaufgaben")
    ap.add_argument("--no-crop", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="nur so viele Trainingsfenster (Schnelltest)")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader-Prozesse (Windows: 0 ist am sichersten)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    root, device = Path(args.data), torch.device(args.device)
    amp = device.type == "cuda"
    out_dir = Path("data/models") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    index = pd.read_parquet(root / "index.parquet").sort_values(["file", "row"]).reset_index(drop=True)
    step = int(np.median(np.diff(index.frame_idx.to_numpy())[index.file.eq(index.file.shift(-1)).to_numpy()[:-1]]))
    clips = Clips(root, index)
    use_crop = clips.crop is not None and not args.no_crop
    ends = windows(index, args.seq, step)
    split = index.split.to_numpy()
    rng = np.random.default_rng(0)
    train_ends = ends[split[ends] == "train"]
    if args.limit:
        train_ends = rng.choice(train_ends, min(args.limit, len(train_ends)), replace=False)
    val_ends = ends[split[ends] == "val"]
    if args.limit:
        val_ends = rng.choice(val_ends, min(args.limit // 4 + 1, len(val_ends)), replace=False)
    print(f"Daten: {len(index):,} Frames, Fenster train {len(train_ends):,} / val {len(val_ends):,}, "
          f"Zoom {'an' if use_crop else 'aus'}, Gerät {device}")

    make = lambda e, shuffle: torch.utils.data.DataLoader(
        Windows(index, clips, e, args.seq), batch_size=args.batch, shuffle=shuffle, num_workers=args.workers,
        pin_memory=amp, drop_last=shuffle)
    train_loader, val_loader = make(train_ends, True), make(val_ends, False)

    # Klassenmitte = Median der echten Werte je Klasse (für die Umrechnung zurück in Grad)
    tr = index.iloc[train_ends]
    b = to_bin(tr.dyaw.to_numpy())
    mids = np.r_[EDGES[0] - 5, (EDGES[:-1] + EDGES[1:]) / 2, EDGES[-1] + 5]
    centers = torch.tensor([np.median(tr.dyaw.to_numpy()[b == k]) if (b == k).any() else mids[k]
                            for k in range(N_BINS)], dtype=torch.float32)

    model = PixelBot(args.width, use_crop=use_crop).to(device)
    print(f"Modell: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} Mio. Parameter")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(train_loader))
    scaler = torch.amp.GradScaler(enabled=amp)
    history, best = [], float("inf")
    for epoch in range(1, args.epochs + 1):
        t0, running = time.time(), []
        for i, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                out = model(batch)
            loss, parts = losses({k: v.float() for k, v in out.items()}, batch, args.aux)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running.append(parts)
            if i % 200 == 0:
                avg = pd.DataFrame(running[-200:]).mean()
                print(f"  Epoche {epoch} Schritt {i}/{len(train_loader)} | " +
                      " ".join(f"{k} {v:.3f}" for k, v in avg.items()) + f" | {(time.time() - t0) / i:.2f} s/Schritt")
        metrics = evaluate(model, val_loader, device, centers.to(device), amp)
        metrics.update(epoch=epoch, minutes=(time.time() - t0) / 60, **{f"train_{k}": v for k, v in
                                                                        pd.DataFrame(running).mean().items()})
        history.append(metrics)
        print(f"Epoche {epoch}: Feuern AUC {metrics['fire_auc']:.3f} | Gegner sichtbar AUC {metrics['visible_auc']:.3f}"
              f" | Maus-Fehler {metrics['yaw_mae']:.2f}° (wiederholen {metrics['yaw_mae_repeat']:.2f}°, "
              f"nichts tun {metrics['yaw_mae_zero']:.2f}°) | {metrics['minutes']:.1f} min")
        state = {"model": model.state_dict(), "args": vars(args), "centers": centers, "epoch": epoch,
                 "use_crop": use_crop, "metrics": metrics}
        torch.save(state, out_dir / "last.pt")
        if metrics["yaw_mae"] < best:
            best = metrics["yaw_mae"]
            torch.save(state, out_dir / "best.pt")
        (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    print(f"Fertig. Bestes Modell: {out_dir / 'best.pt'} (Maus-Fehler {best:.2f}°)")


if __name__ == "__main__":
    main()
