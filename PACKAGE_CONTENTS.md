# Package contents and exclusions

This archive is a curated v2.5.0 source-and-research handover (v2.4.6 plus the paper-reproduction package).

## Included

- Current v2.5.0 Python package (`aeroendure/`), including the new
  `aeroendure/repro/` paper-reproduction package (P1-P5), the
  `gui_repro.py` Paper Reproduction tab, and the papers' tools integrated
  into the main pipeline (`paper_environments.py`, `paper_planners.py`,
  `paper_vehicles.py`, `paper_estimators.py` — selectable in GUI Modules
  1/2/3 like the built-ins).
- Current automated tests (no archived v2.4.2 test logs).
- Current CI, packaging metadata, MIT license, citation metadata, and contribution guidance.
- Current documentation on algorithms, environmental data, integrations, model credibility, references, verification, visualization, and research roadmap.
- Environmental-data examples and the coastal delivery benchmark with its source data, scripts, figures, CSV/JSON outputs, and LaTeX/PDF report.

## Deliberately excluded

- Previous full-project archives and older software releases.
- Historical audit folders, duplicated audit copies, old logs, and stale manifests.
- v2.4.5/v2.4.4/v2.4.3 supervisor guides, archived screenshots, and old document builds.
- Previous-version test archives.
- Redundant wheel/source-distribution copies under `dist/` (the package can be built from `pyproject.toml`).
- Unrelated GUI report assets and old example outputs.

No current package source modules or current coastal-study result files were intentionally removed.
