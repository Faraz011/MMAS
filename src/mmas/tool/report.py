"""Self-contained HTML dissection report (no external assets)."""

from __future__ import annotations


def _tile(label: str, value: str, note: str = "") -> str:
    return f"""
    <div class="tile"><div class="tile-label">{label}</div>
    <div class="tile-value">{value}</div>
    <div class="tile-note">{note}</div></div>"""


def render_html(analysis, pngs: dict[str, str]) -> str:
    s = analysis.summary
    segs = analysis.segments
    mmss = lambda x: f"{int(x // 60)}:{int(x % 60):02d}"

    seg_rows = "".join(
        f"<tr><td>S{int(r.section)}</td><td>{mmss(r.start_s)}–{mmss(r.end_s)}</td>"
        f"<td>{r.arousal_mean:.2f}</td><td>{r.valence_mean:.2f}</td>"
        f"<td>{r.arousal_trend}</td></tr>"
        for r in segs.itertuples())

    alert_rows = "".join(
        f"<li><b>{mmss(a['time_s'])}</b> — {a['type'].replace('_', ' ')} ({a['detail']})</li>"
        for a in analysis.alerts) or "<li>none</li>"

    notes = "".join(f"<li>{n}</li>" for n in analysis.notes)

    img = lambda k: f'<img src="data:image/png;base64,{pngs[k]}" alt="{k}">'

    return f"""<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MMAS — {s['file']}</title>
<style>
  :root {{ --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --line:#e4e3df; }}
  * {{ box-sizing:border-box; margin:0; }}
  body {{ background:var(--surface); color:var(--ink);
         font:15px/1.55 -apple-system,'Segoe UI',Roboto,sans-serif;
         max-width:960px; margin:0 auto; padding:32px 20px 64px; }}
  h1 {{ font-size:22px; }} h2 {{ font-size:16px; margin:36px 0 10px; }}
  .sub {{ color:var(--ink2); font-size:13px; margin:4px 0 24px; }}
  .tiles {{ display:flex; flex-wrap:wrap; gap:10px; }}
  .tile {{ border:1px solid var(--line); border-radius:8px; padding:10px 14px;
           min-width:128px; flex:1; }}
  .tile-label {{ font-size:11px; color:var(--ink2); text-transform:uppercase;
                 letter-spacing:.04em; }}
  .tile-value {{ font-size:20px; font-weight:650; margin-top:2px; }}
  .tile-note {{ font-size:11px; color:var(--ink2); }}
  img {{ max-width:100%; border:1px solid var(--line); border-radius:8px;
         margin:6px 0; }}
  table {{ border-collapse:collapse; width:100%; font-size:13.5px; }}
  th,td {{ text-align:left; padding:6px 10px; border-bottom:1px solid var(--line); }}
  th {{ color:var(--ink2); font-weight:600; }}
  ul {{ padding-left:20px; font-size:14px; }}
  .badge {{ display:inline-block; font-size:11px; border:1px solid var(--line);
            border-radius:99px; padding:1px 9px; color:var(--ink2); margin-left:8px; }}
  footer {{ margin-top:44px; padding-top:14px; border-top:1px solid var(--line);
            font-size:12px; color:var(--ink2); }}
</style></head><body>

<h1>{s['file']}</h1>
<p class="sub">MMAS dissection · {mmss(s.get('duration_s', 0))} ·
emotion quadrant: <b>{s['emotion_quadrant']}</b></p>

<div class="tiles">
{_tile("Arousal", f"{s['arousal_mean']:.2f}", f"range {s['arousal_range'][0]:.2f}–{s['arousal_range'][1]:.2f}")}
{_tile("Valence", f"{s['valence_mean']:.2f}", f"range {s['valence_range'][0]:.2f}–{s['valence_range'][1]:.2f}")}
{_tile("Tension", f"{s['tension_mean']:+.2f}", "arousal − valence")}
{_tile("Tempo", f"{s.get('tempo_bpm', '—')} BPM", "beat-tracked")}
{_tile("Mode", s.get('mode', '—'), f"major weight {s.get('major_weight', '—')}")}
{_tile("Alerts", str(s['n_alerts']), "rule-based")}
</div>

<h2>Emotion trajectory <span class="badge">model estimate · validated</span></h2>
{img('emotions')}

<h2>Emotion-space path <span class="badge">model estimate</span></h2>
{img('trajectory')}

<h2>Structure <span class="badge">heuristic</span></h2>
{img('structure')}
<table><tr><th>Section</th><th>Time</th><th>Arousal</th><th>Valence</th><th>Trend</th></tr>
{seg_rows}</table>

<h2>Musical timelines <span class="badge">measured</span></h2>
{img('musical')}

<h2>Transcription <span class="badge">measured · Basic Pitch</span></h2>
{img('pianoroll')}

<h2>Alerts <span class="badge">heuristic</span></h2>
<ul>{alert_rows}</ul>

<h2>Observations</h2>
<ul>{notes}</ul>

<footer>
Emotion curves are <b>model estimates</b> from the MMAS joint DEAM+PMEmo model
({analysis.engine_config.get('eval', '')}); shaded bands are 95% intervals from
prediction variance across overlapping windows. Musical timelines are direct
signal/transcription measurements. Structure and alerts are labeled heuristics.
Training data is predominantly Western popular music — interpret other genres
with caution.
</footer>
</body></html>"""
