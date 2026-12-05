"""Phase 2: Videos herunterladen, verkleinern und mit Labels speichern.

Lädt jedes Clip-Video einzeln per Byte-Range (ca. 30 MB, kein 1,3-GB-Shard), dekodiert
es, verkleinert die Frames und speichert nur die Gefechtsabschnitte. Kann jederzeit
abgebrochen und neu gestartet werden: fertige Clips werden übersprungen.

Beispiele (aus dem Repo-Root):

    python -m botone.preprocess --dry-run                       # nur Größe abschätzen
    python -m botone.preprocess                                 # Dust II aus 0.1K
    python -m botone.preprocess --release 1k --workers 6        # mehr Daten

Ausgabe in ``data/phase2/<release>_<map>_<B>x<H>_<fps>fps/``:

    clips/<sample_key>.npy      uint8 [N, H, W, 3]  ganzes Bild, verkleinert
    clips/<sample_key>.crop.npy uint8 [N, C, C, 3]  Zoom auf die Bildmitte (Fadenkreuz)
    clips/<sample_key>.parquet  Labels je Frame (Zeile i gehört zu Frame i)
    index.parquet               alle Labels + Datei + Zeile, zum Training
"""

import argparse
import io
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from botone.frames import combat_mask, frame_labels

REPO = "ArnieRamesh/CounterStrike-Dataset"


def hub(path):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(REPO, path, repo_type="dataset")


def match_labels(match_id, map_name, clips, step, pad):
    """Labels aller Clips eines Matches berechnen und auf Gefechte einschränken."""
    from botone.combat import ACTION_COLS, STATE_COLS

    base = f"map={map_name}/match={match_id}"
    states = pd.read_parquet(hub(f"labels/{base}/states.parquet"), columns=STATE_COLS)
    actions = pd.read_parquet(hub(f"labels/{base}/actions.parquet"), columns=ACTION_COLS)
    vis = pd.read_parquet(hub(f"annotations/{base}/visibility.parquet"))
    labels = frame_labels(states, actions, vis, clips, step)
    return labels[combat_mask(labels, pad)]


def process_clip(sample_key, member, frame_ids, size, crop, out_dir, labels):
    """Ein Video laden, gewünschte Frames verkleinert speichern. Läuft in einem eigenen Prozess.

    ``crop = (C, region)``: zusätzlich die mittleren ``region`` x ``region`` Pixel des
    720p-Bilds auf C x C verkleinert speichern (0 = aus).
    """
    import av
    from huggingface_hub import HfFileSystem

    width, height = size
    start = int(member["byte_offset"])
    data = HfFileSystem().cat_file(f"datasets/{REPO}/{member['shard_path']}", start=start,
                                   end=start + int(member["byte_length"]))
    wanted = np.asarray(frame_ids)
    frames = np.zeros((len(wanted), height, width, 3), dtype=np.uint8)
    csize, region = crop
    if csize:
        crops = np.zeros((len(wanted), csize, csize, 3), dtype=np.uint8)
        mid_w, mid_h = round(1280 * csize / region), round(720 * csize / region)
        x0, y0 = (mid_w - csize) // 2, (mid_h - csize) // 2
    pos = {int(f): i for i, f in enumerate(wanted)}
    last = int(wanted.max())
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for i, frame in enumerate(container.decode(stream)):
            if i in pos:
                frames[pos[i]] = frame.reformat(width=width, height=height, format="rgb24",
                                                interpolation="AREA").to_ndarray()
                if csize:
                    mid = frame.reformat(width=mid_w, height=mid_h, format="rgb24", interpolation="AREA")
                    crops[pos[i]] = mid.to_ndarray()[y0:y0 + csize, x0:x0 + csize]
            if i >= last:
                break
    if i < last:
        raise RuntimeError(f"{sample_key}: Video hat nur {i + 1} Frames, gebraucht {last + 1}")
    tmp = out_dir / f"{sample_key}.tmp.npy"
    np.save(tmp, frames)
    if csize:
        np.save(out_dir / f"{sample_key}.crop.npy", crops)
    labels.to_parquet(out_dir / f"{sample_key}.parquet")
    os.replace(tmp, out_dir / f"{sample_key}.npy")  # zuletzt: erst dann gilt der Clip als fertig
    return sample_key, len(wanted), len(data)


def build_index(out_dir):
    parts = []
    for path in sorted((out_dir / "clips").glob("*.parquet")):
        if (path.with_suffix(".npy")).exists():
            df = pd.read_parquet(path)
            parts.append(df.assign(file=path.stem, row=np.arange(len(df))))
    index = pd.concat(parts, ignore_index=True)
    index.to_parquet(out_dir / "index.parquet")
    return index


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", default="0.1k", help="0.1k oder 1k (Standard: 0.1k)")
    ap.add_argument("--map", default="de_dust2")
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--height", type=int, default=72)
    ap.add_argument("--fps", type=int, default=16, choices=[8, 16, 32])
    ap.add_argument("--crop", type=int, default=96, help="Kantenlänge Zoom-Ausschnitt, 0 = aus")
    ap.add_argument("--crop-region", type=int, default=320, help="so viele 720p-Pixel deckt der Zoom ab")
    ap.add_argument("--pad", type=float, default=2.0, help="Sekunden vor/nach Sichtkontakt behalten")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--max-matches", type=int, default=None)
    ap.add_argument("--max-clips", type=int, default=None, help="zum Testen")
    ap.add_argument("--out", default="data/phase2")
    ap.add_argument("--dry-run", action="store_true", help="nur Umfang und Größe abschätzen")
    args = ap.parse_args()

    step = 32 // args.fps
    pad = int(round(args.pad * args.fps))
    out_dir = Path(args.out) / f"{args.release}_{args.map}_{args.width}x{args.height}_{args.fps}fps"
    (out_dir / "clips").mkdir(parents=True, exist_ok=True)

    matches = pd.read_parquet(hub(f"releases/{args.release}/matches.parquet"), columns=["match_id", "split"])
    clips = pd.read_parquet(hub("metadata/clips.parquet"))
    clips = clips[clips["map"].eq(args.map) & clips.match_id.isin(matches.match_id)]
    match_ids = sorted(clips.match_id.unique())[: args.max_matches]
    print(f"{args.release} / {args.map}: {len(match_ids)} Matches, {clips.match_id.isin(match_ids).sum()} Clips "
          f"-> {out_dir}  ({args.width}x{args.height} + Zoom {args.crop}x{args.crop}, {args.fps} FPS, "
          f"±{args.pad:g} s um Sichtkontakt)")

    t0, done_frames, done_bytes = time.time(), 0, 0
    frame_bytes = (args.width * args.height + args.crop ** 2) * 3
    total_frames = total_dl = 0
    for n, match_id in enumerate(match_ids, 1):
        mclips = clips[clips.match_id.eq(match_id)]
        map_name = mclips["map"].iloc[0]
        labels = match_labels(match_id, map_name, mclips, step, pad)
        labels = labels.assign(split=matches.set_index("match_id").split[match_id], match_id=match_id)
        members = pd.read_parquet(hub(f"indexes/members/map={map_name}/match={match_id}/members.parquet"))
        members = members[members.member.eq("rgb.mp4")].set_index("sample_key")
        groups = list(labels.groupby("sample_key", sort=True))[: args.max_clips]
        todo = [(k, g) for k, g in groups if not (out_dir / "clips" / f"{k}.npy").exists()]
        n_frames = sum(len(g) for _, g in groups)
        dl = members.loc[[k for k, _ in todo], "byte_length"].sum()
        total_frames += n_frames
        total_dl += dl
        print(f"[{n}/{len(match_ids)}] {match_id}: {len(groups)} Clips mit Gefecht, {n_frames:,} Frames "
              f"(~{n_frames * frame_bytes / 1e9:.2f} GB), offen {len(todo)} Clips / {dl / 1e9:.1f} GB Download")
        if args.dry_run or not todo:
            continue
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(process_clip, k, members.loc[k].to_dict(), g.frame_idx.to_numpy(),
                                (args.width, args.height), (args.crop, args.crop_region), out_dir / "clips",
                                g.reset_index(drop=True))
                    for k, g in todo]
            for i, job in enumerate(as_completed(jobs), 1):
                _, nf, nb = job.result()
                done_frames += nf
                done_bytes += nb
                if i % 10 == 0 or i == len(jobs):
                    rate = done_bytes / 1e6 / (time.time() - t0)
                    print(f"    {i}/{len(jobs)} Clips | {done_frames:,} Frames | {rate:.0f} MB/s Download")

    print(f"Gesamt: {total_frames:,} Frames ~ {total_frames * frame_bytes / 1e9:.1f} GB auf Platte, "
          f"{total_dl / 1e9:.1f} GB zu laden")
    if not args.dry_run:
        index = build_index(out_dir)
        print(f"Fertig in {(time.time() - t0) / 60:.1f} min: {len(index):,} Frames in {index.file.nunique()} Clips, "
              f"Index: {out_dir / 'index.parquet'}")
        print(index.groupby("split").size().to_string())


if __name__ == "__main__":
    main()
