"""Closed-Loop-Zieltest: Der Bot steuert die Maus über mehrere Frames selbst.

Für jedes Gefecht (Gegner wird sichtbar und bleibt es mindestens ``steps`` Frames)
laufen Gegner und eigene Position wie aufgezeichnet weiter, aber die Blickrichtung
kommt vom Modell. Damit wirken sich Fehler des Bots auf seine nächsten Eingaben aus
(wie später im echten Spiel). Gemessen wird der Winkel zwischen Fadenkreuz und Kopf.
"""

import numpy as np
import pandas as pd

from botone.combat import HISTORY


def engagements(df, steps=24):
    """Startzeilen von Gefechten: erster sichtbarer Frame, Ziel bleibt ``steps`` Frames gleich."""
    df = df.sort_values(["match_id", "round_idx", "pov_idx", "frame_idx"]).reset_index(drop=True)
    starts = []
    key = df[["match_id", "round_idx", "pov_idx"]].astype(str).agg("|".join, axis=1).to_numpy()
    frame, enemy = df.frame_idx.to_numpy(), df.enemy_id.to_numpy()
    for i in np.flatnonzero(df.frames_visible.to_numpy() == 0):
        j = i + steps
        if j <= len(df) and (key[i:j] == key[i]).all() and (np.diff(frame[i:j]) == 1).all() and (enemy[i:j] == enemy[i]).all():
            starts.append(i)
    idx = np.array(starts)[:, None] + np.arange(steps)[None, :]
    return df, idx


def rollout(df, idx, features, predict_mouse):
    """Bot zielt selbst. ``predict_mouse(X) -> (dyaw, dpitch)``. Gibt Winkelfehler [n, steps] zurück."""
    n, steps = idx.shape
    off_yaw = np.zeros(n)  # Blick echt minus Blick Bot (aufsummiert)
    off_pitch = np.zeros(n)
    hist = {k: np.zeros((n, 2)) for k in range(HISTORY)}
    for k in range(HISTORY):  # Verlauf vor dem ersten Frame: echt
        hist[k] = df.loc[idx[:, 0], [f"h{k}_dyaw", f"h{k}_dpitch"]].to_numpy(float)
    err_bot = np.zeros((n, steps))
    prev = None
    for s in range(steps):
        rows = df.loc[idx[:, s]].copy()
        rows["yaw_err"] = rows.yaw_err.to_numpy() + off_yaw
        rows["pitch_err"] = rows.pitch_err.to_numpy() + off_pitch
        rows["pitch"] = rows.pitch.to_numpy() - off_pitch
        if prev is not None:
            rows["yaw_err_vel"] = rows.yaw_err.to_numpy() - prev[0]
            rows["pitch_err_vel"] = rows.pitch_err.to_numpy() - prev[1]
        for k in range(HISTORY):
            rows[f"h{k}_dyaw"], rows[f"h{k}_dpitch"] = hist[k][:, 0], hist[k][:, 1]
        err_bot[:, s] = np.hypot(rows.yaw_err, rows.pitch_err)
        prev = (rows.yaw_err.to_numpy(), rows.pitch_err.to_numpy())
        dyaw, dpitch = predict_mouse(rows[features])
        # Echte Bewegung in diesem Schritt vs. Bot-Bewegung -> Versatz wächst
        real = df.loc[idx[:, s], ["dyaw", "dpitch"]].to_numpy(float)
        off_yaw += real[:, 0] - dyaw
        off_pitch += real[:, 1] - dpitch
        for k in range(HISTORY - 1, 0, -1):
            hist[k] = hist[k - 1]
        hist[0] = np.stack([dyaw, dpitch], axis=1)
    return err_bot


def human_error(df, idx):
    return np.hypot(df.yaw_err.to_numpy()[idx], df.pitch_err.to_numpy()[idx])


def frozen_error(df, idx):
    """Maus nicht bewegen: Fehler, wenn der Blick ab Frame 0 eingefroren wäre."""
    yaw = df.yaw_err.to_numpy()[idx].copy()
    pitch = df.pitch_err.to_numpy()[idx].copy()
    cum_yaw = np.cumsum(df.dyaw.to_numpy()[idx], axis=1)
    cum_pitch = np.cumsum(df.dpitch.to_numpy()[idx], axis=1)
    yaw[:, 1:] += cum_yaw[:, :-1]
    pitch[:, 1:] += cum_pitch[:, :-1]
    return np.hypot(yaw, pitch)


def summary(curves, threshold=2.0):
    """Median-Fehler und Anteil 'auf dem Ziel' (< threshold Grad) je Schritt."""
    return pd.DataFrame({name: {"median_err_end": np.median(c[:, -1]),
                                "on_target_end_pct": 100 * (c[:, -1] < threshold).mean(),
                                "frames_to_target_median": np.median(np.argmax(np.c_[c < threshold, np.ones(len(c), bool)], axis=1))}
                         for name, c in curves.items()}).T
