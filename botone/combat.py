"""Phase 1: Gefechts-Datensatz aus Zustand, Aktionen und Sichtbarkeit bauen.

Eine Zeile = ein Video-Frame (32 Hz) aus Sicht eines Spielers, in dem mindestens
ein Gegner sichtbar ist. Eingaben sind nur Dinge, die der Spieler wissen kann:
eigener Zustand, sichtbare Gegner (Winkel, Distanz, Bildposition) und die eigenen
letzten Aktionen. Ziel ist die Aktion in den nächsten zwei Ticks (= nächster Frame).

Zeitliche Konvention der Daten: ``actions.delta_yaw`` bei Tick t ist die Drehung
von t-1 nach t, steckt also schon in ``states.yaw`` bei Tick t. Deshalb werden die
Ziele aus den Ticks t+1 und t+2 gebildet.
"""

from pathlib import Path

import numpy as np
import pandas as pd

EYE_STAND = 64.0  # Augenhöhe stehend (Units)
EYE_DUCK_DROP = 18.0  # wie viel tiefer die Augen geduckt sind
SCREEN_W, SCREEN_H = 1280, 720
HISTORY = 4  # vergangene Frames als Eingabe

BUTTONS = ["fire", "forward", "back", "left", "right", "duck", "jump", "walk"]
TARGETS = ["dyaw", "dpitch"] + BUTTONS

WEAPON_CLASS = {
    "rifle": {7, 8, 10, 13, 16, 39, 60},
    "sniper": {9, 11, 38, 40},
    "pistol": {1, 2, 3, 4, 30, 32, 36, 61, 63, 64},
    "smg": {17, 19, 23, 24, 26, 33, 34},
    "heavy": {14, 25, 27, 28, 29, 35},
    "grenade": {43, 44, 45, 46, 47, 48},
    "c4": {49},
    "taser": {31},
}
WEAPON_CODES = {name: i + 1 for i, name in enumerate(WEAPON_CLASS)}  # 0 = Messer/sonstiges


def weapon_class(ids):
    out = np.zeros(len(ids), dtype=np.int8)
    ids = pd.Series(ids).fillna(-1).astype(int).to_numpy()
    for name, members in WEAPON_CLASS.items():
        out[np.isin(ids, list(members))] = WEAPON_CODES[name]
    return out


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def aim_error(me, enemy):
    """Winkel vom Fadenkreuz zum Kopf des Gegners (Grad, Yaw/Pitch wie im Spiel)."""
    dx = enemy["pos_x"] - me["pos_x"]
    dy = enemy["pos_y"] - me["pos_y"]
    eye = me["pos_z"] + EYE_STAND - EYE_DUCK_DROP * me["duck_amount"]
    head = enemy["pos_z"] + EYE_STAND - EYE_DUCK_DROP * enemy["duck_amount"]
    flat = np.hypot(dx, dy)
    yaw_err = wrap(np.degrees(np.arctan2(dy, dx)) - me["yaw"])
    pitch_err = -np.degrees(np.arctan2(head - eye, flat)) - me["pitch"]
    return yaw_err, pitch_err, np.hypot(flat, head - eye)


STATE_COLS = [
    "tick", "player_id", "pitch", "yaw", "pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z",
    "grounded", "duck_amount", "active_weapon_id", "is_scoped", "is_reloading", "ammo_clip",
    "player_alive", "health", "armor_value", "flash_duration",
]
ACTION_COLS = ["tick", "player_id", "delta_yaw", "delta_pitch"] + BUTTONS


def _lookup(table, ticks, players, cols):
    """Zeilen aus einer (tick, player_id)-indizierten Tabelle als dict von float-Arrays."""
    rows = table.reindex(pd.MultiIndex.from_arrays([ticks, players]))
    return {c: rows[c].to_numpy(dtype=float, na_value=np.nan) for c in cols}


def _frame_actions(actions, ticks, players, offsets):
    """Aktionen über mehrere Ticks zusammenfassen: Maus summiert, Tasten = irgendwann gedrückt."""
    parts = [_lookup(actions, ticks + o, players, ["delta_yaw", "delta_pitch"] + BUTTONS) for o in offsets]
    out = {
        "dyaw": sum(np.nan_to_num(p["delta_yaw"]) for p in parts),
        "dpitch": sum(np.nan_to_num(p["delta_pitch"]) for p in parts),
        "_valid": np.logical_and.reduce([~np.isnan(p["delta_yaw"]) for p in parts]),
    }
    for b in BUTTONS:
        out[b] = np.logical_or.reduce([np.nan_to_num(p[b]) > 0 for p in parts])
    return out


def build_match(states, actions, visibility, clips):
    """Gefechts-Frames eines Matches bauen.

    states, actions: Label-Tabellen des Matches. visibility: annotations/visibility.parquet.
    clips: Zeilen aus ``ds.clips`` dieses Matches (round_idx, pov_idx, player_id).
    """
    states = states[STATE_COLS].set_index(["tick", "player_id"]).sort_index()
    actions = actions[ACTION_COLS].set_index(["tick", "player_id"]).sort_index()

    frames = visibility[visibility.camera_known].merge(
        clips[["round_idx", "pov_idx", "player_id"]], on=["round_idx", "pov_idx"])
    frames = frames.reset_index(drop=True)
    frames["frame_id"] = np.arange(len(frames))

    # Alle Gegner pro Frame auffalten
    ex = frames[["frame_id", "tick", "player_id", "players"]].explode("players").dropna(subset=["players"])
    info = pd.DataFrame(ex.players.tolist(), index=ex.index)
    ex = pd.concat([ex.drop(columns="players"), info.rename(columns={"player_id": "enemy_id"})], axis=1)
    ex = ex[ex.relation.eq("enemy") & ex.visible.astype(bool)].reset_index(drop=True)
    if ex.empty:
        return pd.DataFrame()

    me = _lookup(states, ex.tick, ex.player_id, ["pos_x", "pos_y", "pos_z", "duck_amount", "yaw", "pitch"])
    en = _lookup(states, ex.tick, ex.enemy_id, ["pos_x", "pos_y", "pos_z", "duck_amount", "health", "vel_x", "vel_y"])
    ex["yaw_err"], ex["pitch_err"], ex["dist"] = aim_error(me, en)
    # Wie hat sich der Fehler seit dem letzten Frame verändert? (Gegner-/Eigenbewegung)
    me_prev = _lookup(states, ex.tick - 2, ex.player_id, ["pos_x", "pos_y", "pos_z", "duck_amount", "yaw", "pitch"])
    en_prev = _lookup(states, ex.tick - 2, ex.enemy_id, ["pos_x", "pos_y", "pos_z", "duck_amount"])
    yaw_prev, pitch_prev, _ = aim_error(me_prev, en_prev)
    ex["yaw_err_vel"] = wrap(ex.yaw_err - yaw_prev)
    ex["pitch_err_vel"] = ex.pitch_err - pitch_prev
    ex["enemy_health"] = en["health"]
    # Seitliche Geschwindigkeit des Gegners quer zur Sichtlinie
    los = np.arctan2(en["pos_y"] - me["pos_y"], en["pos_x"] - me["pos_x"])
    ex["enemy_strafe"] = -np.sin(los) * en["vel_x"] + np.cos(los) * en["vel_y"]
    box = np.stack(ex.bbox.to_numpy()).astype(float)
    ex["box_dx"] = (box[:, 0] + box[:, 2]) / 2 - SCREEN_W / 2
    ex["box_dy"] = (box[:, 1] + box[:, 3]) / 2 - SCREEN_H / 2
    ex["box_h"] = box[:, 3] - box[:, 1]
    ex["ang"] = np.hypot(ex.yaw_err, ex.pitch_err)

    # Ziel = sichtbarer Gegner, der dem Fadenkreuz am nächsten ist
    ex = ex.sort_values(["frame_id", "ang"])
    n_vis = ex.groupby("frame_id").size()
    second = ex.groupby("frame_id").ang.nth(1)
    target = ex.groupby("frame_id").head(1).set_index("frame_id")
    keep = ["enemy_id", "yaw_err", "pitch_err", "dist", "yaw_err_vel", "pitch_err_vel", "enemy_health",
            "enemy_strafe", "box_dx", "box_dy", "box_h", "smoke_possible"]
    out = frames.set_index("frame_id")[["round_idx", "pov_idx", "frame_idx", "tick", "player_id"]].join(
        target[keep], how="inner")
    out["n_visible"] = n_vis.reindex(out.index).to_numpy()
    out["second_ang"] = second.reindex(out.index).fillna(180).to_numpy()
    out["smoke_possible"] = out.smoke_possible.astype(bool)

    # Wie viele Frames ist schon (durchgehend) ein Gegner sichtbar? -> Reaktionszeit
    vis_all = frames.frame_id.isin(out.index).to_numpy()
    run = np.zeros(len(frames), dtype=np.int32)
    same_clip = (frames.round_idx.eq(frames.round_idx.shift()) & frames.pov_idx.eq(frames.pov_idx.shift())
                 & frames.frame_idx.eq(frames.frame_idx.shift() + 1)).to_numpy()
    for i in range(len(frames)):
        run[i] = (run[i - 1] + 1 if (i and same_clip[i] and vis_all[i - 1]) else 0) if vis_all[i] else 0
    out["frames_visible"] = run[out.index]

    # Eigener Zustand
    t, p = out.tick.to_numpy(), out.player_id.to_numpy()
    own = _lookup(states, t, p, ["yaw", "pitch", "vel_x", "vel_y", "vel_z", "grounded", "duck_amount",
                                 "active_weapon_id", "is_scoped", "is_reloading", "ammo_clip",
                                 "player_alive", "health", "armor_value", "flash_duration"])
    yaw = np.radians(own["yaw"])
    out["speed_fwd"] = np.cos(yaw) * own["vel_x"] + np.sin(yaw) * own["vel_y"]
    out["speed_side"] = -np.sin(yaw) * own["vel_x"] + np.cos(yaw) * own["vel_y"]
    for c in ["pitch", "vel_z", "grounded", "duck_amount", "is_scoped", "is_reloading", "ammo_clip",
              "health", "armor_value", "flash_duration"]:
        out[c] = own[c]
    out["weapon_class"] = weapon_class(own["active_weapon_id"])
    out = out[own["player_alive"] > 0]
    t, p = out.tick.to_numpy(), out.player_id.to_numpy()

    # Verlauf: die letzten HISTORY Frames (je 2 Ticks), jüngster zuerst
    for k in range(HISTORY):
        h = _frame_actions(actions, t, p, offsets=(-2 * k - 1, -2 * k))
        out[f"h{k}_dyaw"], out[f"h{k}_dpitch"] = h["dyaw"], h["dpitch"]
        for b in BUTTONS:
            out[f"h{k}_{b}"] = h[b]

    # Ziel: nächster Frame (Ticks t+1, t+2)
    y = _frame_actions(actions, t, p, offsets=(1, 2))
    for c in TARGETS:
        out[c] = y[c]
    out = out[y["_valid"]]
    return out.reset_index(drop=True)


def feature_columns(df):
    skip = {"round_idx", "pov_idx", "frame_idx", "tick", "player_id", "enemy_id", "match_id", "map", "split",
            *TARGETS}
    return [c for c in df.columns if c not in skip]


def build_release(ds, matches, cache_dir, download, log=print):
    """Alle Matches bauen und als Parquet cachen. ``matches``: DataFrame mit match_id, map, split."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, m in enumerate(matches.itertuples(), 1):
        path = cache_dir / f"{m.match_id}.parquet"
        if not path.exists():
            states = pd.read_parquet(ds.label_path(m.match_id, "states"), columns=STATE_COLS)
            actions = pd.read_parquet(ds.label_path(m.match_id, "actions"), columns=ACTION_COLS)
            vis = pd.read_parquet(download(f"annotations/map={m.map}/match={m.match_id}/visibility.parquet"))
            clips = ds.clips[ds.clips.match_id.eq(m.match_id)]
            build_match(states, actions, vis, clips).to_parquet(path)
        df = pd.read_parquet(path).assign(match_id=m.match_id, map=m.map, split=m.split)
        parts.append(df)
        log(f"[{i}/{len(matches)}] {m.map} {m.match_id}: {len(df):,} Gefechts-Frames")
    return pd.concat(parts, ignore_index=True)
