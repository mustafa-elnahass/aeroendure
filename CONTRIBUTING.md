# Contributing to AeroEndure

Thanks for considering a contribution! The project is maintained by one
person (Mustafa Elnahass), so please keep changes focused and tested.

## Ground rules

1. **Contract first.** New vehicles / power systems / environments /
   optimizers must satisfy the existing duck-typed contracts (see
   `docs/INTEGRATIONS.md`). No new interfaces without discussion.
2. **Tests with every PR.** `pytest tests -q` must pass on Python 3.9-3.12
   (CI enforces this). New models need at least one analytic ground truth
   (e.g. battery E = P*t/eta, loiter distance = 2*pi*r*loops).
3. **No new core dependencies.** Optional integrations go behind lazy
   imports + `pyproject.toml` extras (`[web]`, ...).
4. **Reproducibility.** Defaults must keep the published v1 numbers
   reproducible (frozen wind, no turn power, constant eta). New physics is
   opt-in via arguments, and goes into the CHANGELOG with the numbers it
   changes.
5. **Style.** Match the surrounding code: numpy docstrings, dataclass
   results, module self-tests under `if __name__ == "__main__"`.

## Development setup

```bash
# After publication, clone the repository URL shown on its GitHub page. Until
# then, work from the extracted project directory.
git clone <GITHUB_REPOSITORY_URL>
cd aeroendure
pip install -e .[dev]
pytest tests -q
python run_integration_demo.py        # writes report_assets/
```

## Good first issues

Look for the `good first issue` label: adapters (pvlib / PyBaMM /
NeuralFoil), GPX time-tag handling, more mission types, documentation
translations (English / Chinese).

## Bug reports

Open an issue with: AeroEndure version, Python version, minimal code that
reproduces, expected vs actual output.
