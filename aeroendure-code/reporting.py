# -*- coding: utf-8 -*-
"""
AeroEndure mission report (v2): self-contained HTML
====================================================
Turns FrameworkResults + figures into one portable mission_report.html:
summary table, best-strategy callout, embedded PNG figures (base64) and the
reproduction metadata. Standard library only (no Jinja dependency); the
ReportManager hooks this via `generate(..., html=True)`.
"""
import base64
import html as _html
import os
from datetime import datetime

from aeroendure import __version__


def _embed_png(path: str) -> str:
    """Base64-embed a PNG so the report travels as a single file."""
    if not path or not os.path.exists(path):
        return ""
    with open(path, "rb") as fh:
        b64 = base64.b64encode(fh.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


CSS = """
body { font-family: 'Segoe UI', Arial, sans-serif; margin: 0; background: #f4f6f8; }
.wrap { max-width: 1080px; margin: 0 auto; padding: 24px 16px 48px; }
header { background: #16324f; color: #fff; padding: 22px 24px; border-radius: 8px; }
header h1 { margin: 0 0 6px; font-size: 22px; }
header .meta { color: #bcd2e8; font-size: 13px; }
.callout { background: #e8f2fb; border-left: 4px solid #2a7fb8; padding: 12px 16px;
           margin: 18px 0; border-radius: 4px; }
table { border-collapse: collapse; width: 100%; background: #fff; font-size: 14px;
        box-shadow: 0 1px 3px rgba(0,0,0,.08); }
th, td { border: 1px solid #dde4ea; padding: 7px 10px; text-align: right; }
th { background: #16324f; color: #fff; text-align: center; }
td:first-child, th:first-child { text-align: left; }
tr:nth-child(even) { background: #f2f6fa; }
img.figure { max-width: 100%; height: auto; display: block; margin: 14px auto;
             border: 1px solid #dde4ea; border-radius: 6px; background: #fff; }
h2 { color: #16324f; margin-top: 30px; font-size: 18px; }
footer { color: #6b7a88; font-size: 12px; margin-top: 34px; }
"""


def generate_html(scenarios, out_path: str, title: str = "AeroEndure mission report",
                  figure_paths=None, csv_path: str = None, meta: str = ""):
    """
    Write the self-contained HTML mission report.

    scenarios : list of (name, FrameworkResult) | FrameworkResult | dict
    """
    from aeroendure.framework import FrameworkResult

    if isinstance(scenarios, FrameworkResult):
        items = [(scenarios.scenario, scenarios)]
    elif isinstance(scenarios, dict):
        items = list(scenarios.items())
    else:
        items = [(name, fr) for name, fr in scenarios]

    parts = []
    parts.append("<!DOCTYPE html><html><head><meta charset='utf-8'>")
    parts.append("<meta name='viewport' content='width=device-width, initial-scale=1'>")
    parts.append(f"<title>{_html.escape(title)}</title><style>{CSS}</style></head><body>")
    parts.append("<div class='wrap'><header>")
    parts.append(f"<h1>{_html.escape(title)}</h1>")
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    parts.append(f"<div class='meta'>Generated {stamp} &middot; "
                 f"AeroEndure v{_html.escape(__version__)} "
                 f"&middot; Mustafa Elnahass (BIT)</div>")
    parts.append("</header>")

    # best-overall callout
    best_rows = []
    for name, fr in items:
        if fr.strategies:
            b = fr.best
            best_rows.append(f"<b>{_html.escape(str(name))}</b> "
                             f"({fr.uav_label}): {b.label} → "
                             f"{b.E_total_Wh:.2f} Wh ({b.saved_pct:.1f}% saved)")
    if best_rows:
        parts.append("<div class='callout'><b>Best strategy per scenario:</b><br>"
                     + "<br>".join(best_rows) + "</div>")

    # results tables
    parts.append("<h2>Results</h2><table><tr><th>scenario</th><th>vehicle</th>"
                 "<th>battery</th><th>strategy</th><th>energy (Wh)</th>"
                 "<th>time (s)</th><th>SOC end</th><th>saved vs baseline (%)</th></tr>")
    for name, fr in items:
        for row in fr.all_rows():
            parts.append(
                f"<tr><td>{_html.escape(str(row['scenario']))}</td>"
                f"<td>{_html.escape(str(row['vehicle']))}</td>"
                f"<td>{_html.escape(str(row['battery']))}</td>"
                f"<td>{_html.escape(str(row['strategy']))}</td>"
                f"<td>{row['energy_Wh']}</td><td>{row['time_s']}</td>"
                f"<td>{row['soc_end']}</td><td>{row['saved_vs_baseline_pct']}</td></tr>")
    parts.append("</table>")

    # embedded figures
    if figure_paths:
        parts.append("<h2>Figures</h2>")
        for p in figure_paths:
            src = _embed_png(p)
            if src:
                parts.append(f"<img class='figure' src='{src}' "
                             f"alt='{_html.escape(os.path.basename(p))}'>")

    parts.append("<footer>")
    if csv_path:
        parts.append(f"Summary CSV: {_html.escape(str(csv_path))}<br>")
    if meta:
        parts.append(f"{_html.escape(meta)}<br>")
    parts.append("Reproduce with <code>python run_integration_demo.py</code> — "
                 "models and references: see the repository "
                 "<code>references/REFERENCES.md</code>.")
    parts.append("</footer></div></body></html>")

    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
    return out_path


if __name__ == "__main__":
    print("reporting module: use ReportManager.generate(..., html=True)")
