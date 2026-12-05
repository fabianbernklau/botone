"""Phase 3: Den Pixel-Bot in CS2 spielen lassen (nur offline, CS2 mit -insecure).

Ablauf, 16-mal pro Sekunde: CS2-Fenster abfotografieren -> wie im Training verkleinern
(Gesamtbild + Zoom auf die Mitte) -> Modell -> Maus und Tasten per Windows-SendInput.
HP, Munition und Waffe kommen per Game State Integration (GSI) aus dem Spiel.

Bedienung:  F8 = Bot an/aus   F10 = beenden   (beim Ausschalten werden alle Tasten losgelassen)
Eingaben gehen nur raus, wenn das CS2-Fenster im Vordergrund ist.

Beispiele (aus dem Repo-Root):

    .venv\\Scripts\\python -m botone.play                       # spielen
    .venv\\Scripts\\python -m botone.play --dry-run             # nur zuschauen, keine Eingaben
    python -m botone.play --video clip.mp4                      # ohne Spiel an einem Video testen

Vor dem ersten Start: Anleitung in Obsidian (Projekte/botone/Ingame-Test) bzw. configs/botone/.
"""

import argparse
import ctypes
import json
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer

import av
import numpy as np
import torch

from botone.combat import BUTTONS, WEAPON_CODES, weapon_class
from botone.train_pixel import STATE_NUM, STATE_SCALE, PixelBot

GAME_W, GAME_H = 1280, 720
M_YAW = 0.022  # CS2: Grad pro Mausimpuls bei Sensitivity 1
WEAPON_IDS = {"deagle": 1, "elite": 2, "fiveseven": 3, "glock": 4, "ak47": 7, "aug": 8, "awp": 9, "famas": 10,
              "g3sg1": 11, "galilar": 13, "m249": 14, "m4a1": 16, "mac10": 17, "p90": 19, "mp5sd": 23,
              "ump45": 24, "xm1014": 25, "bizon": 26, "mag7": 27, "negev": 28, "sawedoff": 29, "tec9": 30,
              "taser": 31, "hkp2000": 32, "mp7": 33, "mp9": 34, "nova": 35, "p250": 36, "scar20": 38,
              "sg556": 39, "ssg08": 40, "flashbang": 43, "hegrenade": 44, "smokegrenade": 45, "molotov": 46,
              "decoy": 47, "incgrenade": 48, "c4": 49, "m4a1_silencer": 60, "usp_silencer": 61, "cz75a": 63,
              "revolver": 64}


# ----------------------------------------------------------------------------- Bildvorverarbeitung

class Preprocess:
    """Exakt wie botone.preprocess: swscale-AREA auf 128x72 und Zoom-Ausschnitt der Mitte."""

    def __init__(self, width=128, height=72, crop=96, region=320):
        self.width, self.height, self.crop = width, height, crop
        self.mid_w, self.mid_h = round(GAME_W * crop / region), round(GAME_H * crop / region)
        self.x0, self.y0 = (self.mid_w - crop) // 2, (self.mid_h - crop) // 2

    def __call__(self, frame):
        """``frame``: av.VideoFrame in 1280x720 (beliebiges Format)."""
        full = frame.reformat(width=self.width, height=self.height, format="rgb24", interpolation="AREA")
        mid = frame.reformat(width=self.mid_w, height=self.mid_h, format="rgb24", interpolation="AREA")
        crop = mid.to_ndarray()[self.y0:self.y0 + self.crop, self.x0:self.x0 + self.crop]
        return full.to_ndarray(), np.ascontiguousarray(crop)


class VideoSource:
    """Frames aus einer Videodatei, auf die Bot-Frequenz ausgedünnt (zum Testen ohne Spiel)."""

    def __init__(self, path, fps):
        self.container = av.open(str(path))
        stream = self.container.streams.video[0]
        self.step = max(1, round(float(stream.average_rate) / fps))
        self.frames = self.container.decode(stream)

    def grab(self):
        for i, frame in enumerate(self.frames):
            if i % self.step == 0:
                if (frame.width, frame.height) != (GAME_W, GAME_H):
                    frame = frame.reformat(width=GAME_W, height=GAME_H)
                return frame
        return None


class ScreenSource:
    """Client-Bereich des CS2-Fensters per mss abfotografieren (Windows)."""

    def __init__(self, title):
        import mss

        self.user32 = ctypes.windll.user32
        try:  # echte Pixel statt skalierter Koordinaten (Windows-Anzeigeskalierung, z. B. 125 %)
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            self.user32.SetProcessDPIAware()
        self.hwnd = self.user32.FindWindowW(None, title)
        if not self.hwnd:
            sys.exit(f"Fenster '{title}' nicht gefunden. Läuft CS2 im Fenstermodus?")
        self.mss = mss.mss()

    def region(self):
        rect = ctypes.wintypes.RECT()
        self.user32.GetClientRect(self.hwnd, ctypes.byref(rect))
        pt = ctypes.wintypes.POINT(0, 0)
        self.user32.ClientToScreen(self.hwnd, ctypes.byref(pt))
        return {"left": pt.x, "top": pt.y, "width": rect.right, "height": rect.bottom}

    def focused(self):
        return self.user32.GetForegroundWindow() == self.hwnd

    def grab(self):
        region = self.region()
        if (region["width"], region["height"]) != (GAME_W, GAME_H) and not getattr(self, "_warned", False):
            print(f"Hinweis: CS2-Fenster ist {region['width']}x{region['height']}, erwartet 1280x720 (wird skaliert)")
            self._warned = True
        shot = np.asarray(self.mss.grab(region))  # BGRA
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(shot[:, :, :3]), format="bgr24")
        if (frame.width, frame.height) != (GAME_W, GAME_H):
            frame = frame.reformat(width=GAME_W, height=GAME_H, interpolation="AREA")
        return frame


# ----------------------------------------------------------------------------- Eingaben (Windows)

KEY_SCANCODES = {"forward": 0x11, "back": 0x1F, "left": 0x1E, "right": 0x20,  # W S A D
                 "duck": 0x1D, "jump": 0x39, "walk": 0x2A}  # Strg, Leertaste, Shift (CS2-Standard)


class Input:
    """Maus relativ und Tasten per SendInput (DirectInput-Scancodes, funktioniert mit Raw Input)."""

    def __init__(self):
        from ctypes import wintypes

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                        ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                        ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]

        class _U(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("pad", ctypes.c_byte * 32)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("u", _U)]

        self.INPUT, self.MOUSEINPUT, self.KEYBDINPUT = INPUT, MOUSEINPUT, KEYBDINPUT
        self.send = ctypes.windll.user32.SendInput
        self.down = set()
        self.rest = [0.0, 0.0]  # Nachkommastellen der Mausbewegung mitnehmen

    def _send(self, item):
        self.send(1, ctypes.byref(item), ctypes.sizeof(item))

    def mouse_move(self, dx, dy):
        self.rest[0] += dx
        self.rest[1] += dy
        ix, iy = int(self.rest[0]), int(self.rest[1])
        self.rest[0] -= ix
        self.rest[1] -= iy
        if ix or iy:
            self._send(self.INPUT(0, mi=self.MOUSEINPUT(ix, iy, 0, 0x0001, 0, 0)))  # MOVE

    def set_button(self, name, pressed):
        if pressed == (name in self.down):
            return
        if name == "fire":
            flag = 0x0002 if pressed else 0x0004  # LEFTDOWN / LEFTUP
            self._send(self.INPUT(0, mi=self.MOUSEINPUT(0, 0, 0, flag, 0, 0)))
        else:
            flags = 0x0008 | (0 if pressed else 0x0002)  # SCANCODE | KEYUP
            self._send(self.INPUT(1, ki=self.KEYBDINPUT(0, KEY_SCANCODES[name], flags, 0, 0)))
        (self.down.add if pressed else self.down.discard)(name)

    def release_all(self):
        for name in list(self.down):
            self.set_button(name, False)


class NoInput:
    def mouse_move(self, dx, dy):
        pass

    def set_button(self, name, pressed):
        pass

    def release_all(self):
        pass


def key_pressed(vk):
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


# ----------------------------------------------------------------------------- Game State Integration

class GameState:
    """Kleiner HTTP-Server, an den CS2 per GSI HP, Munition und Waffe schickt."""

    def __init__(self, port):
        self.data = {"health": 100.0, "ammo_clip": 30.0, "weapon_class": WEAPON_CODES["rifle"], "alive": True}
        self.last = 0.0
        state = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                self.send_response(200)
                self.end_headers()
                try:
                    state.update(json.loads(body))
                except ValueError:
                    pass

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def update(self, msg):
        player = msg.get("player") or {}
        if player.get("steamid") and msg.get("provider", {}).get("steamid") not in (None, player["steamid"]):
            self.data["alive"] = False  # tot, wir schauen jemand anderem zu
            self.last = time.time()
            return
        st = player.get("state") or {}
        if "health" in st:
            self.data["health"] = float(st["health"])
            self.data["alive"] = st["health"] > 0
        for w in (player.get("weapons") or {}).values():
            if w.get("state") == "active":
                name = str(w.get("name", "")).removeprefix("weapon_")
                self.data["weapon_class"] = int(weapon_class([WEAPON_IDS.get(name, -1)])[0])
                self.data["ammo_clip"] = float(w.get("ammo_clip", 0) or 0)
        self.last = time.time()


class FixedState:
    data = {"health": 100.0, "ammo_clip": 30.0, "weapon_class": WEAPON_CODES["rifle"], "alive": True}
    last = 0.0


# ----------------------------------------------------------------------------- Bot

class Bot:
    def __init__(self, checkpoint, device, threshold, sample):
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        args = ckpt["args"]
        self.seq = args["seq"]
        self.model = PixelBot(args["width"], use_crop=ckpt["use_crop"]).to(device).eval()
        self.model.load_state_dict(ckpt["model"])
        self.centers = ckpt["centers"].to(device)
        self.device, self.threshold, self.sample = device, threshold, sample
        self.full, self.crop = deque(maxlen=self.seq), deque(maxlen=self.seq)
        self.prev = np.zeros(2 + len(BUTTONS), dtype=np.float32)
        self.speed = np.zeros(2)  # geschätzte Laufgeschwindigkeit (vorwärts, seitlich)
        print(f"Modell: {checkpoint} (Epoche {ckpt['epoch']}, Zoom {'an' if ckpt['use_crop'] else 'aus'})")

    def reset(self):
        self.full.clear()
        self.crop.clear()
        self.prev[:] = 0
        self.speed[:] = 0

    @torch.no_grad()
    def step(self, full, crop, hud, dt):
        self.full.append(full)
        self.crop.append(crop)
        while len(self.full) < self.seq:  # Start: ersten Frame wiederholen
            self.full.appendleft(full)
            self.crop.appendleft(crop)
        held = {b: float(v > 0) for b, v in zip(BUTTONS, self.prev[2:])}
        # Geschwindigkeit grob aus den eigenen Tasten schätzen (GSI liefert sie nicht)
        target = np.array([held["forward"] - held["back"], held["left"] - held["right"]], float)
        target *= 130 if held["walk"] or held["duck"] else 250
        self.speed += (target - self.speed) * min(1.0, dt * 8)
        state = {"health": hud["health"], "ammo_clip": hud["ammo_clip"], "is_scoped": 0.0,
                 "speed_fwd": self.speed[0], "speed_side": self.speed[1],
                 "duck_amount": float(held["duck"]), "grounded": 1.0}
        t = lambda x: torch.from_numpy(np.stack(x))[None].to(self.device)
        batch = {"full": t(self.full), "crop": t(self.crop),
                 "state": torch.tensor([[state[c] / STATE_SCALE.get(c, 1) for c in STATE_NUM]],
                                       dtype=torch.float32, device=self.device),
                 "weapon": torch.tensor([hud["weapon_class"]], device=self.device),
                 "prev": torch.from_numpy(self.prev)[None].to(self.device)}
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            out = self.model(batch)
        probs = {k: out[k].float().softmax(-1)[0] for k in ("yaw", "pitch")}
        if self.sample:
            dyaw, dpitch = (float(self.centers[torch.multinomial(probs[k], 1)]) for k in ("yaw", "pitch"))
        else:
            dyaw, dpitch = (float(probs[k] @ self.centers) for k in ("yaw", "pitch"))
        p_buttons = torch.sigmoid(out["buttons"].float())[0].cpu().numpy()
        buttons = {b: bool(p > self.threshold.get(b, 0.5)) for b, p in zip(BUTTONS, p_buttons)}
        self.prev[0] = np.sign(dyaw) * np.log1p(abs(dyaw))
        self.prev[1] = np.sign(dpitch) * np.log1p(abs(dpitch))
        self.prev[2:] = [buttons[b] for b in BUTTONS]
        visible = float(torch.sigmoid(out["visible"].float())[0])
        return dyaw, dpitch, buttons, dict(zip(BUTTONS, p_buttons)), visible


# ----------------------------------------------------------------------------- Hauptschleife

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="data/models/pixelbot/best.pt")
    ap.add_argument("--sensitivity", type=float, default=1.0, help="deine CS2-Sensitivity (Einstellungen)")
    ap.add_argument("--fps", type=int, default=16, help="wie im Training (16)")
    ap.add_argument("--fire-threshold", type=float, default=0.5)
    ap.add_argument("--sample", action="store_true", help="Maus zufällig aus der Verteilung ziehen statt Mittelwert")
    ap.add_argument("--no-move", action="store_true", help="nur zielen und schießen, nicht laufen")
    ap.add_argument("--dry-run", action="store_true", help="keine Eingaben senden, nur anzeigen")
    ap.add_argument("--video", help="statt Spiel ein Video abspielen (Test ohne CS2)")
    ap.add_argument("--log", help="CSV mit allen Entscheidungen schreiben")
    ap.add_argument("--window", default="Counter-Strike 2")
    ap.add_argument("--gsi-port", type=int, default=3000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    bot = Bot(args.model, device, {"fire": args.fire_threshold}, args.sample)
    prep = Preprocess()
    offline = args.video is not None
    source = VideoSource(args.video, args.fps) if offline else ScreenSource(args.window)
    hud = FixedState() if offline else GameState(args.gsi_port)
    send = NoInput() if (offline or args.dry_run) else Input()
    deg_to_counts = 1.0 / (args.sensitivity * M_YAW)
    period = 1.0 / args.fps
    active = offline
    log = open(args.log, "w") if args.log else None
    if log:
        log.write("t,dyaw,dpitch,visible," + ",".join(f"p_{b}" for b in BUTTONS) + "\n")
    if not offline:
        print("Bereit. F8 = Bot an/aus, F10 = beenden." + (" (Dry-Run: keine Eingaben)" if args.dry_run else ""))
        print(f"GSI wartet auf CS2 an Port {args.gsi_port} …")

    f8_was, n, t_start, last = False, 0, time.time(), time.time()
    try:
        while True:
            t0 = time.time()
            if not offline:
                if key_pressed(0x79):  # F10
                    break
                f8 = key_pressed(0x77)  # F8
                if f8 and not f8_was:
                    active = not active
                    send.release_all()
                    bot.reset()
                    print("Bot AN" if active else "Bot AUS")
                f8_was = f8
                if not active or not source.focused() or not hud.data["alive"]:
                    send.release_all()
                    time.sleep(period)
                    continue
            frame = source.grab()
            if frame is None:
                break
            full, crop = prep(frame)
            dyaw, dpitch, buttons, p, visible = bot.step(full, crop, hud.data, t0 - last)
            last = t0
            if args.no_move:
                for b in ("forward", "back", "left", "right", "jump", "duck", "walk"):
                    buttons[b] = False
            for b, pressed in buttons.items():
                send.set_button(b, pressed)
            # Maus über den Frame verteilen (4 Teilschritte) statt eines Sprungs
            dx, dy = -dyaw * deg_to_counts, dpitch * deg_to_counts
            for _ in range(4):
                send.mouse_move(dx / 4, dy / 4)
                if not offline:
                    time.sleep(max(0.0, (period - (time.time() - t0)) / 5))
            n += 1
            if log:
                log.write(f"{t0 - t_start:.3f},{dyaw:.4f},{dpitch:.4f},{visible:.3f}," +
                          ",".join(f"{p[b]:.3f}" for b in BUTTONS) + "\n")
            if n % (args.fps * 2) == 0:
                gsi = "" if offline else f" | GSI {'ok' if time.time() - hud.last < 5 else 'FEHLT'}"
                rate = n / (time.time() - t_start)
                print(f"{rate:5.1f} Hz | Gegner {visible:.2f} | Feuer {p['fire']:.2f} | Maus {dyaw:+.2f}°/{dpitch:+.2f}° "
                      f"| Tasten {''.join(b[0].upper() for b, v in buttons.items() if v) or '-'}{gsi}")
            if not offline:
                time.sleep(max(0.0, period - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        send.release_all()
        if log:
            log.close()
        print(f"Beendet nach {n} Schritten.")


if __name__ == "__main__":
    if sys.platform == "win32":
        import ctypes.wintypes  # noqa: F401  (für RECT/POINT)
    main()
