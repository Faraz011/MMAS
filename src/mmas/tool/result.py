"""Analysis result: dataframes, charts, and the self-contained HTML report.

Chart styling follows the repo's data-viz conventions: validated categorical
palette (blue=arousal, aqua=valence, yellow=tension with direct labels),
one scale per axis, thin marks, recessive grid, direct labeling.
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# validated reference palette (light mode)
C_AROUSAL = "#2a78d6"   # blue  (slot 1)
C_VALENCE = "#1baf7a"   # aqua  (slot 2)
C_TENSION = "#eda100"   # yellow (slot 3 — relief rule: always direct-labeled)
C_SURFACE = "#fcfcfb"
C_TEXT = "#0b0b0b"
C_TEXT2 = "#52514e"
C_GRID = "#e4e3df"


def _mmss(s: float) -> str:
    return f"{int(s // 60)}:{int(s % 60):02d}"


def _style_ax(ax):
    ax.set_facecolor(C_SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C_GRID)
    ax.tick_params(colors=C_TEXT2, labelsize=9)
    ax.grid(True, color=C_GRID, linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)


def _time_axis(ax, tmax):
    ticks = np.arange(0, tmax + 1, 30 if tmax > 90 else 15)
    ax.set_xticks(ticks)
    ax.set_xticklabels([_mmss(t) for t in ticks])
    ax.set_xlim(0, tmax)


@dataclass
class MMASAnalysis:
    audio_path: Path
    emotions: pd.DataFrame          # time, arousal, valence, tension (+_std) — model ESTIMATES
    musical: pd.DataFrame           # measured timelines
    midi: object = None             # pretty_midi transcription
    engine_config: dict = field(default_factory=dict)
    descriptors: dict = field(default_factory=dict)

    # ------------------------------------------------------------ derived
    @property
    def segments(self) -> pd.DataFrame:
        from .dissect import segment_sections
        if not hasattr(self, "_segments"):
            self._segments = segment_sections(self.emotions)
        return self._segments

    @property
    def alerts(self) -> list:
        from .dissect import find_alerts
        if not hasattr(self, "_alerts"):
            self._alerts = find_alerts(self.emotions)
        return self._alerts

    @property
    def notes(self) -> list:
        from .dissect import link_events
        if not hasattr(self, "_notes"):
            self._notes = link_events(self.emotions, self.musical)
        return self._notes

    @property
    def summary(self) -> dict:
        e = self.emotions
        quad_a, quad_v = e.arousal.mean() >= 0.5, e.valence.mean() >= 0.5
        quadrant = {(True, True): "Happy-Energetic", (True, False): "Tense-Agitated",
                    (False, True): "Peaceful-Content", (False, False): "Sad-Calm"}[(quad_a, quad_v)]
        return {
            "file": self.audio_path.name,
            "arousal_mean": round(float(e.arousal.mean()), 3),
            "arousal_range": [round(float(e.arousal.min()), 3), round(float(e.arousal.max()), 3)],
            "valence_mean": round(float(e.valence.mean()), 3),
            "valence_range": [round(float(e.valence.min()), 3), round(float(e.valence.max()), 3)],
            "tension_mean": round(float(e.tension.mean()), 3),
            "emotion_quadrant": quadrant,
            "n_alerts": len(self.alerts),
            **self.descriptors,
        }

    # -------------------------------------------------------------- plots
    def _fig(self, w, h):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(w, h), facecolor=C_SURFACE, dpi=110)
        return fig, plt

    def plot_emotions(self):
        """A/V on one [0,1] axis; tension on its own axis below (one scale per axis)."""
        fig, plt = self._fig(9.5, 4.6)
        e = self.emotions
        gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1], hspace=0.35)
        ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        tmax = e.time.iloc[-1]

        for ax, cols in ((ax1, [("arousal", C_AROUSAL), ("valence", C_VALENCE)]),
                         (ax2, [("tension", C_TENSION)])):
            _style_ax(ax)
            for name, color in cols:
                ax.fill_between(e.time, e[name] - 1.96 * e[f"{name}_std"],
                                e[name] + 1.96 * e[f"{name}_std"], color=color, alpha=0.14,
                                linewidth=0)
                ax.plot(e.time, e[name], color=color, linewidth=2)
                ax.annotate(name, (e.time.iloc[-1], e[name].iloc[-1]),
                            xytext=(6, 0), textcoords="offset points",
                            color=color, fontsize=9.5, fontweight="bold", va="center")
            _time_axis(ax, tmax)
        ax1.set_ylim(0, 1)
        ax1.set_ylabel("arousal / valence [0–1]", color=C_TEXT2, fontsize=9)
        ax1.legend(handles=[plt.Line2D([], [], color=C_AROUSAL, lw=2, label="arousal"),
                            plt.Line2D([], [], color=C_VALENCE, lw=2, label="valence")],
                   loc="upper left", frameon=False, fontsize=8.5, labelcolor=C_TEXT2)
        lim = max(0.5, np.abs(e.tension).max() * 1.2)
        ax2.set_ylim(-lim, lim)
        ax2.axhline(0, color=C_GRID, linewidth=1)
        ax2.set_ylabel("tension (A−V)", color=C_TEXT2, fontsize=9)
        ax1.set_title("Emotion trajectory (model estimate, 95% band)",
                      color=C_TEXT, fontsize=11, loc="left")
        return fig

    def plot_trajectory(self):
        fig, plt = self._fig(4.8, 4.6)
        ax = fig.add_subplot(111)
        _style_ax(ax)
        e = self.emotions
        # sequential blue ramp encodes time along the path
        from matplotlib.collections import LineCollection
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("seq", ["#9ec5f4", "#2a78d6", "#0d366b"])
        pts = np.column_stack([e.valence, e.arousal]).reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap=cmap, linewidth=2)
        lc.set_array(e.time.values[:-1])
        ax.add_collection(lc)
        ax.scatter([e.valence.iloc[0]], [e.arousal.iloc[0]], s=48, color="#9ec5f4",
                   zorder=3, edgecolor=C_SURFACE, linewidth=1.5)
        ax.scatter([e.valence.iloc[-1]], [e.arousal.iloc[-1]], s=48, color="#0d366b",
                   zorder=3, edgecolor=C_SURFACE, linewidth=1.5)
        ax.annotate("start", (e.valence.iloc[0], e.arousal.iloc[0]), xytext=(6, 6),
                    textcoords="offset points", fontsize=8.5, color=C_TEXT2)
        ax.annotate("end", (e.valence.iloc[-1], e.arousal.iloc[-1]), xytext=(6, 6),
                    textcoords="offset points", fontsize=8.5, color=C_TEXT2)
        ax.axhline(0.5, color=C_GRID, linewidth=1)
        ax.axvline(0.5, color=C_GRID, linewidth=1)
        for x, y, lab in ((0.97, 0.97, "happy-\nenergetic"), (0.03, 0.97, "tense-\nagitated"),
                          (0.97, 0.03, "peaceful"), (0.03, 0.03, "sad-calm")):
            ax.text(x, y, lab, transform=ax.transAxes, fontsize=8, color=C_TEXT2,
                    ha="right" if x > 0.5 else "left", va="top" if y > 0.5 else "bottom")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("valence", color=C_TEXT2, fontsize=9)
        ax.set_ylabel("arousal", color=C_TEXT2, fontsize=9)
        ax.set_title("Emotion-space path (light→dark = time)", color=C_TEXT,
                     fontsize=11, loc="left")
        return fig

    def plot_structure(self):
        fig, plt = self._fig(9.5, 2.8)
        ax = fig.add_subplot(111)
        _style_ax(ax)
        e, segs = self.emotions, self.segments
        for i, row in segs.iterrows():
            if i % 2 == 0:
                ax.axvspan(row.start_s, row.end_s, color="#efeeea", zorder=0)
            ax.text((row.start_s + row.end_s) / 2, 0.965, f"S{int(row.section)}",
                    ha="center", fontsize=8.5, color=C_TEXT2)
        ax.plot(e.time, e.arousal, color=C_AROUSAL, linewidth=2)
        ax.annotate("arousal", (e.time.iloc[-1], e.arousal.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", color=C_AROUSAL, fontsize=9.5,
                    fontweight="bold", va="center")
        for al in self.alerts:
            ax.plot([al["time_s"]], [0.06], marker="^", color="#e34948", markersize=6,
                    clip_on=False)
        _time_axis(ax, e.time.iloc[-1])
        ax.set_ylim(0, 1)
        ax.set_title("Structure (heuristic sections) & alerts (▲)", color=C_TEXT,
                     fontsize=11, loc="left")
        return fig

    def plot_musical(self):
        fig, plt = self._fig(9.5, 4.6)
        m = self.musical
        panels = [("note_density", "note density (notes/s)"),
                  ("loudness_db", "loudness (dBFS)"),
                  ("brightness_hz", "brightness (Hz)"),
                  ("major_weight", "major weight [0–1]"),
                  ("beat_entropy", "beat entropy"),
                  ("dissonance", "dissonance ratio")]
        for i, (col, label) in enumerate(panels):
            ax = fig.add_subplot(2, 3, i + 1)
            _style_ax(ax)
            ax.plot(m.time, m[col], color=C_AROUSAL, linewidth=1.6)
            ax.set_title(label, fontsize=9, color=C_TEXT2, loc="left")
            ax.tick_params(labelsize=7.5)
            if col == "major_weight":
                ax.set_ylim(0, 1)
                ax.axhline(0.5, color=C_GRID, linewidth=1)
        fig.suptitle("Measured musical timelines", color=C_TEXT, fontsize=11, x=0.01,
                     ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        return fig

    def plot_pianoroll(self):
        fig, plt = self._fig(9.5, 3.0)
        ax = fig.add_subplot(111)
        _style_ax(ax)
        if self.midi is not None:
            for inst in self.midi.instruments:
                for note in inst.notes:
                    ax.plot([note.start, note.end], [note.pitch, note.pitch],
                            color=C_AROUSAL, linewidth=1.4, alpha=0.75,
                            solid_capstyle="round")
        _time_axis(ax, self.emotions.time.iloc[-1])
        ax.set_ylabel("MIDI pitch", color=C_TEXT2, fontsize=9)
        ax.set_title("Transcribed melody & harmony (Basic Pitch)", color=C_TEXT,
                     fontsize=11, loc="left")
        return fig

    # ------------------------------------------------------------- export
    def to_json(self) -> dict:
        return {
            "summary": self.summary,
            "emotions": self.emotions.round(4).to_dict(orient="list"),
            "musical": self.musical.round(4).to_dict(orient="list"),
            "segments": self.segments.to_dict(orient="records"),
            "alerts": self.alerts,
            "notes": self.notes,
            "model": {"validation": self.engine_config.get("eval", ""),
                      "training": self.engine_config.get("training", "")},
        }

    def save_report(self, out_dir: str | Path) -> Path:
        from .report import render_html
        out = Path(out_dir) / self.audio_path.stem
        out.mkdir(parents=True, exist_ok=True)

        pngs = {}
        for name in ("emotions", "trajectory", "structure", "musical", "pianoroll"):
            fig = getattr(self, f"plot_{name}")()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight",
                        facecolor=fig.get_facecolor())
            (out / f"{name}.png").write_bytes(buf.getvalue())
            pngs[name] = base64.b64encode(buf.getvalue()).decode()
            import matplotlib.pyplot as plt
            plt.close(fig)

        (out / "analysis.json").write_text(json.dumps(self.to_json(), indent=2))
        html = render_html(self, pngs)
        report = out / "report.html"
        report.write_text(html, encoding="utf-8")
        return report

    def __repr__(self):
        s = self.summary
        return (f"MMASAnalysis({s['file']}: quadrant={s['emotion_quadrant']}, "
                f"arousal={s['arousal_mean']}, valence={s['valence_mean']}, "
                f"{len(self.segments)} sections, {s['n_alerts']} alerts)")
