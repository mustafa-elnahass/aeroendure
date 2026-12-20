# -*- coding: utf-8 -*-
"""
AeroEndure Visualization (v1)
=============================
Live mission playback: watch the UAV fly the route while ground speed,
airspeed, wind along the path, power and state-of-charge update in real time.

    Environment -> Mission -> Vehicle -> Battery -> Optimizers -> ANIMATION

Four synchronized panels per frame:
  1. X-Y route map        — path, traveled trail, UAV marker, payload drops
  2. Altitude profile     — z vs distance, current position
  3. Wind along path      — green = tailwind, red = headwind, current position
  4. SOC + power          — battery state and demanded power, current position

Embeddable (the GUI's Animation tab) or standalone:

    python visualize_v1.py          # runs the demo scenario and animates it

Public API:
    anim = MissionAnimator()
    anim.set_data(framework, result, run="best")   # run: 'best'|'baseline'|strategy name
    anim.attach(parent_widget)                     # embeds toolbar + canvas
"""

import io
import base64

try:
    import tkinter as tk
    from tkinter import ttk
    _TK_OK = True
except Exception:                       # headless environments can still import
    tk = None
    ttk = None
    _TK_OK = False

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

EPS = 1e-9


class MissionAnimator:
    """Frame-by-frame mission playback, Tk-embeddable or standalone."""

    def __init__(self, fps_target_ms: int = 40):
        self.fps_target_ms = fps_target_ms
        self._after_id = None
        self._playing = False
        self._i = 0
        self._photo = None
        self._attached = False
        self.fig = Figure(figsize=(9.8, 6.2), dpi=92)
        self._has_data = False

    # --------------------------------------------------
    # Data
    # --------------------------------------------------
    def set_data(self, framework, result, run: str = "best"):
        """Load a pipeline result. run: 'best' | 'baseline' | strategy label."""
        if run == "best":
            er = result.best
        elif run == "baseline":
            er = result.baseline
        else:
            er = next((s for s in result.strategies if s.label == run),
                      result.best)
        self.fw, self.result, self.er = framework, result, er
        plan = framework.plan
        self.pos = np.asarray(plan.positions, dtype=float)
        self.dist = np.asarray(plan.distance_m, dtype=float)
        self.N = len(self.dist)
        self.v = np.asarray(er.v, dtype=float)
        self.Va = np.asarray(er.Va, dtype=float)
        self.P = np.asarray(er.P_total, dtype=float)
        self.SOC = np.asarray(er.SOC, dtype=float)
        self.w = (np.asarray(er.w_along, dtype=float)
                  if er.w_along is not None else np.zeros(self.N))
        self.payload = np.asarray(er.payload_kg, dtype=float)
        dt = np.asarray(er.dt, dtype=float)
        self.t_cum = np.concatenate([[0.0], np.cumsum(dt)])[:self.N]
        self.T = float(np.sum(dt))
        # payload drop points (delivery missions)
        drops = np.where(np.diff(self.payload) < -1e-9)[0] + 1
        self.drop_idx = drops.tolist()
        self._i = 0
        self._has_data = True
        if self._attached:
            self._sync_run_selector()
            self.draw_frame(self._i)

    # --------------------------------------------------
    # Embedding (GUI Animation tab)
    # --------------------------------------------------
    def attach(self, parent):
        """Build toolbar + canvas inside `parent` (a ttk.Frame)."""
        if not _TK_OK:
            raise RuntimeError("tkinter is required for the mission animator "
                               "(install python3-tk, or run on a machine "
                               "with a display)")
        self.parent = parent
        bar = ttk.Frame(parent, padding=(4, 3))
        bar.pack(fill="x", side="top")

        self.btn_play = ttk.Button(bar, text="▶  Play", width=10,
                                   command=self.toggle)
        self.btn_play.pack(side="left")
        ttk.Button(bar, text="⟲  Reset", width=9, command=self.reset).pack(
            side="left", padx=(6, 0))
        ttk.Label(bar, text="speed").pack(side="left", padx=(12, 2))
        self.speed = ttk.Combobox(bar, state="readonly", width=5,
                                  values=["0.5x", "1x", "2x", "4x", "8x"])
        self.speed.current(1)
        self.speed.pack(side="left")
        ttk.Label(bar, text="run").pack(side="left", padx=(12, 2))
        self.run_sel = ttk.Combobox(bar, state="readonly", width=30,
                                    values=["Best"])
        self.run_sel.current(0)
        self.run_sel.pack(side="left")
        self.run_sel.bind("<<ComboboxSelected>>",
                          lambda _e: self.set_data(self.fw, self.result,
                                                   self._run_key()))
        self.frame_lbl = ttk.Label(bar, text="point 0/0")
        self.frame_lbl.pack(side="left", padx=(12, 0))

        holder = ttk.Frame(parent)
        holder.pack(fill="both", expand=True)
        self.img_lbl = ttk.Label(holder, justify="center",
                                 text="Run the pipeline (toolbar, top left),\n"
                                      "then press ▶ Play to watch the mission fly.")
        self.img_lbl.pack(anchor="center", expand=True)
        self._attached = True

    def _run_key(self) -> str:
        val = self.run_sel.get()
        if val.startswith("Best"):
            return "best"
        if val.startswith("Baseline"):
            return "baseline"
        return val

    def _sync_run_selector(self):
        opts = ["Best"] + ["Baseline"] + [s.label for s in self.result.strategies]
        self.run_sel.config(values=opts)
        if self._run_key() == "best" or self.run_sel.get() == "Best":
            self.run_sel.current(0)

    # --------------------------------------------------
    # Playback control
    # --------------------------------------------------
    def toggle(self):
        if not self._has_data:
            return
        self._playing = not self._playing
        self.btn_play.config(text="❚❚  Pause" if self._playing else "▶  Play")
        if self._playing:
            self._tick()

    def play(self):
        if self._has_data and not self._playing:
            self.toggle()

    def pause(self):
        if self._playing:
            self.toggle()

    def reset(self):
        self.pause()
        self._i = 0
        if self._has_data and self._attached:
            self.draw_frame(0)

    def _tick(self):
        if not (self._playing and self._attached):
            return
        try:
            alive = bool(self.img_lbl.winfo_exists())
        except tk.TclError:
            alive = False
        if not alive:
            self._playing = False
            return
        try:
            mult = float(self.speed.get().rstrip("x"))
        except (ValueError, tk.TclError):
            mult = 1.0
        self._i += 1
        if self._i >= self.N:
            self._i = 0                      # loop the playback
        self.draw_frame(self._i)
        # pace: real-time-ish at 1x up to 24 frames/s
        sim_dt = self.t_cum[min(self._i, self.N - 1)] - \
            self.t_cum[max(self._i - 1, 0)]
        ms = int(np.clip(1000.0 * sim_dt / max(mult, EPS),
                         self.fps_target_ms, 400))
        self._after_id = self.img_lbl.after(max(ms, self.fps_target_ms),
                                            self._tick)

    # --------------------------------------------------
    # Frame rendering
    # --------------------------------------------------
    def draw_frame(self, i: int):
        if not self._has_data:
            return
        i = int(np.clip(i, 0, self.N - 1))
        self.fig.clf()
        ax0 = self.fig.add_subplot(2, 2, 1)   # X-Y route
        ax1 = self.fig.add_subplot(2, 2, 2)   # altitude
        ax2 = self.fig.add_subplot(2, 2, 3)   # wind along path
        ax3 = self.fig.add_subplot(2, 2, 4)   # SOC + power

        d_i = self.dist[i]
        er_lbl = self.er.label

        # ---- 1: route map -------------------------------------------------
        ax0.plot(self.pos[:, 0], self.pos[:, 1], color="0.78", lw=1.2,
                 label="prescribed path (geometry fixed)")
        ax0.plot(self.pos[:i + 1, 0], self.pos[:i + 1, 1], color="#1f5fbf",
                 lw=2.0, label="progress along prescribed path")
        for k in self.drop_idx:
            ax0.plot(self.pos[k, 0], self.pos[k, 1], "x", color="crimson",
                     ms=8, mew=2)
        if self.drop_idx:
            ax0.plot([], [], "x", color="crimson", ms=8, mew=2,
                     label="payload drop")
        ax0.plot(self.pos[0, 0], self.pos[0, 1], "o", color="green", ms=7,
                 label="start")
        ax0.plot(self.pos[-1, 0], self.pos[-1, 1], "s", color="black", ms=6,
                 label="end")
        ax0.plot(self.pos[i, 0], self.pos[i, 1], "^", color="red", ms=11)
        ax0.set_title("Prescribed path (geometry not optimized)")
        ax0.set_xlabel("x (m)")
        ax0.set_ylabel("y (m)")
        ax0.set_aspect("equal", adjustable="datalim")
        ax0.grid(True, alpha=.3)
        ax0.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, 1))

        # ---- 2: altitude ---------------------------------------------------
        ax1.plot(self.dist, self.pos[:, 2], color="#555", lw=1.4)
        ax1.plot(self.dist[:i + 1], self.pos[:i + 1, 2], color="#7a5195",
                 lw=2.2)
        ax1.axvline(d_i, color="red", ls=":", lw=1)
        ax1.plot(d_i, self.pos[i, 2], "o", color="#7a5195", ms=6)
        ax1.set_title("Altitude profile")
        ax1.set_xlabel("Distance (m)")
        ax1.set_ylabel("z (m)")
        ax1.grid(True, alpha=.3)

        # ---- 3: wind along path --------------------------------------------
        ax2.fill_between(self.dist, 0, self.w, where=self.w >= 0,
                         color="#2ca02c", alpha=.35, interpolate=True)
        ax2.fill_between(self.dist, 0, self.w, where=self.w < 0,
                         color="#d62728", alpha=.35, interpolate=True)
        ax2.plot(self.dist, self.w, color="#333", lw=1.0)
        ax2.axhline(0, color="0.6", lw=.8)
        ax2.axvline(d_i, color="red", ls=":", lw=1)
        ax2.plot(d_i, self.w[i], "o", color="black", ms=5)
        ax2.set_title("Wind along path  (green tailwind / red headwind)")
        ax2.set_xlabel("Distance (m)")
        ax2.set_ylabel("w (m/s)")
        ax2.grid(True, alpha=.3)

        # ---- 4: SOC + power --------------------------------------------------
        ax3.plot(self.dist, self.SOC, color="#1f77b4", lw=1.8)
        ax3.fill_between(self.dist, 0, self.SOC, color="#1f77b4", alpha=.12)
        ax3.axvline(d_i, color="red", ls=":", lw=1)
        ax3.plot(d_i, self.SOC[i], "o", color="#1f77b4", ms=6)
        ax3.set_ylim(0, max(1.05, float(np.max(self.SOC)) * 1.05))
        ax3.set_ylabel("SOC", color="#1f77b4")
        ax3.set_xlabel("Distance (m)")
        ax3.grid(True, alpha=.3)
        ax3b = ax3.twinx()
        ax3b.plot(self.dist, self.P, color="#ff7f0e", lw=1.2)
        ax3b.plot(d_i, self.P[i], "o", color="#ff7f0e", ms=5)
        ax3b.set_ylabel("Power (W)", color="#ff7f0e")

        self.fig.suptitle(
            f"{er_lbl}  —  t = {self.t_cum[i]:6.1f} / {self.T:.1f} s   |   "
            f"v = {self.v[i]:5.1f} m/s   |   Va = {self.Va[i]:5.1f} m/s   |   "
            f"SOC = {self.SOC[i] * 100:5.1f}%   |   payload = {self.payload[i]:.1f} kg",
            fontsize=10)
        self.fig.tight_layout(rect=[0, 0, 1, 0.94])

        buf = io.BytesIO()
        self.fig.savefig(buf, format="png")
        self._photo = tk.PhotoImage(
            data=base64.b64encode(buf.getvalue()).decode("ascii"))
        self.img_lbl.config(image=self._photo, text="")
        if self._attached:
            self.frame_lbl.config(text=f"point {i + 1}/{self.N}")


# ------------------------------------------------------------
# Standalone demo: python -m aeroendure.animator
# ------------------------------------------------------------
def main():
    if not _TK_OK:
        raise RuntimeError("tkinter is required for the mission animator "
                           "(install python3-tk, or run on a machine "
                           "with a display)")
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from aeroendure.environment import TurbulentEnvironment
    from aeroendure.mission import LoiterMission
    from aeroendure.vehicles import Fixed_Wing
    from aeroendure.energy import LithiumBattery
    from aeroendure.framework import AeroEndureFramework

    env = TurbulentEnvironment(turbulence_model="VonKarman",
                               base_speed=6.0, seed=42)
    mission = LoiterMission(center=(0, 0, 500), radius=250, n_loops=2,
                            v_nominal=15)
    uav = Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08, eta_prop=0.7)
    battery = LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0)
    fw = AeroEndureFramework(env, mission, uav, battery, v_baseline=15.0,
                             label="standalone_demo")
    print("Running pipeline (Primary + Secondary + MPC)…")
    result = fw.optimize()
    print(f"Best: {result.best.label} ({result.best.saved_pct:.1f}% saved)"
          " — opening animation window…")

    root = tk.Tk()
    root.title("AeroEndure — mission playback")
    root.geometry("1040x780")
    animator = MissionAnimator()
    frame = ttk.Frame(root, padding=6)
    frame.pack(fill="both", expand=True)
    animator.attach(frame)
    animator.set_data(fw, result, run="best")
    animator.play()
    root.mainloop()


if __name__ == "__main__":
    main()
