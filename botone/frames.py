"""Phase 2: Labels pro gespeichertem Video-Frame und Auswahl der Gefechtsabschnitte."""

import numpy as np
import pandas as pd

from botone.combat import (
    ACTION_COLS,
    BUTTONS,
    SCREEN_H,
    SCREEN_W,
    STATE_COLS,
    _frame_actions,
    _lookup,
    aim_error,
    weapon_class,
)

# Was pro Frame gespeichert wird. Ziele = Aktion bis zum nächsten gespeicherten Frame.
TARGETS = ["dyaw", "dpitch"] + BUTTONS
# Zusatzinfos: fürs Filtern, für Hilfsaufgaben (Gegner finden) und für die Auswertung.
AUX = ["enemy_visible", "n_visible", "yaw_err", "pitch_err", "dist", "box_x1", "box_y1", "box_x2", "box_y2"]
# Was ein Spieler auch ohne Bild weiß (z. B. aus dem HUD) und dem Modell mitgegeben werden darf.
STATE = ["health", "weapon_class", "ammo_clip", "is_scoped", "speed_fwd", "speed_side", "duck_amount", "grounded"]


def frame_labels(states, actions, visibility, clips, step):
    """Labels für jeden ``step``-ten Frame aller Clips eines Matches.

    states/actions: Label-Tabellen des Matches, visibility: annotations/visibility.parquet,
    clips: Zeilen aus metadata/clips.parquet (round_idx, pov_idx, player_id, sample_key).
    Ziele summieren die Ticks t+1 .. t+2*step (bei 32 FPS liegen 2 Ticks zwischen Frames).
    """
    states = states[STATE_COLS].set_index(["tick", "player_id"]).sort_index()
    actions = actions[ACTION_COLS].set_index(["tick", "player_id"]).sort_index()
    frames = visibility[visibility.frame_idx % step == 0].merge(
        clips[["round_idx", "pov_idx", "player_id", "sample_key"]], on=["round_idx", "pov_idx"])
    frames = frames.sort_values(["sample_key", "frame_idx"]).reset_index(drop=True)
    t, p = frames.tick.to_numpy(), frames.player_id.to_numpy()

    out = frames[["sample_key", "frame_idx", "tick"]].copy()
    y = _frame_actions(actions, t, p, offsets=tuple(range(1, 2 * step + 1)))
    for c in TARGETS:
        out[c] = y[c]
    out["valid"] = y["_valid"] & frames.camera_known.to_numpy()

    own = _lookup(states, t, p, ["yaw", "vel_x", "vel_y", "health", "active_weapon_id", "ammo_clip",
                                 "is_scoped", "duck_amount", "grounded", "player_alive"])
    yaw = np.radians(own["yaw"])
    out["speed_fwd"] = np.cos(yaw) * own["vel_x"] + np.sin(yaw) * own["vel_y"]
    out["speed_side"] = -np.sin(yaw) * own["vel_x"] + np.cos(yaw) * own["vel_y"]
    for c in ["health", "ammo_clip", "is_scoped", "duck_amount", "grounded"]:
        out[c] = own[c]
    out["weapon_class"] = weapon_class(own["active_weapon_id"])
    out["valid"] &= own["player_alive"] > 0

    # Sichtbare Gegner: der dem Fadenkreuz nächste ist das Ziel
    ex = frames[["tick", "player_id", "players"]].explode("players").dropna(subset=["players"])
    for c in AUX:
        out[c] = np.nan
    out["enemy_visible"] = False
    out["n_visible"] = 0
    if not ex.empty:
        info = pd.DataFrame(ex.players.tolist(), index=ex.index)
        ex = pd.concat([ex.drop(columns="players"), info.rename(columns={"player_id": "enemy_id"})], axis=1)
        ex = ex[ex.relation.eq("enemy") & ex.visible.astype(bool)]
    if not ex.empty:
        me = _lookup(states, ex.tick, ex.player_id, ["pos_x", "pos_y", "pos_z", "duck_amount", "yaw", "pitch"])
        en = _lookup(states, ex.tick, ex.enemy_id, ["pos_x", "pos_y", "pos_z", "duck_amount"])
        ex["yaw_err"], ex["pitch_err"], ex["dist"] = aim_error(me, en)
        box = np.stack(ex.bbox.to_numpy()).astype(float)
        ex["box_x1"], ex["box_y1"] = box[:, 0] / SCREEN_W, box[:, 1] / SCREEN_H
        ex["box_x2"], ex["box_y2"] = box[:, 2] / SCREEN_W, box[:, 3] / SCREEN_H
        ex["ang"] = np.hypot(ex.yaw_err, ex.pitch_err)
        ex = ex.sort_values("ang")
        best = ex[~ex.index.duplicated()]
        cols = ["yaw_err", "pitch_err", "dist", "box_x1", "box_y1", "box_x2", "box_y2"]
        out.loc[best.index, cols] = best[cols].to_numpy()
        out.loc[best.index, "enemy_visible"] = True
        out.loc[best.index, "n_visible"] = ex.index.value_counts().reindex(best.index).to_numpy()
    out["n_visible"] = out.n_visible.astype(np.int8)
    return out


def combat_mask(labels, pad):
    """Frames behalten, die höchstens ``pad`` gespeicherte Frames von einem sichtbaren Gegner entfernt sind."""
    keep = np.zeros(len(labels), dtype=bool)
    for _, idx in labels.groupby("sample_key", sort=False).indices.items():
        vis = labels.enemy_visible.to_numpy()[idx].astype(float)
        if vis.any():
            keep[idx] = np.convolve(vis, np.ones(2 * pad + 1), mode="same") > 0
    return keep & labels.valid.to_numpy()
