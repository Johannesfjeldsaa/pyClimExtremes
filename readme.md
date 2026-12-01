## Getting started

pyClimExtremes needs Python ≥ 3.12 (tested with 3.12). It can be installed with
**uv**, with **pip** in a plain virtual environment, or into a **conda**
environment. All examples install the package in editable mode from a local
checkout:

```bash
git clone git@github.com:Johannesfjeldsaa/pyClimExtremes.git
cd pyClimExtremes
```

### What gets installed

| Install | Packages |
|---|---|
| core (default) | numpy, scipy, netCDF4, matplotlib, tqdm, numba |
| extra `dev` | core + ipykernel, cartopy, nc-time-axis, xarray, dask, black, isort, ruff, mypy, pytest, vulture, radon |
| extra `gpu_support` | core + numba-cuda (CUDA 12) |

The extras are optional: a default install contains only the core
dependencies, and extras are added explicitly, as in `pip install -e ".[dev]"`.
Several extras can be combined (`".[dev,gpu_support]"`).

### Option 1: uv (reproducible via `uv.lock`)

Install uv once (see <https://docs.astral.sh/uv/>):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then, from the repository root and depending on what you want/need:

```bash
uv sync                          # core only, into ./.venv
uv sync --extra dev
uv sync --extra gpu_support
uv sync --all-extras
source .venv/bin/activate
```

- `uv sync` installs exactly the versions in `uv.lock` and the Python version in
  `.python-version`; uv downloads that Python if needed.
- `uv sync` makes the environment match the request: going back from
  `uv sync --extra dev` to `uv sync` removes the dev tools again (add
  `--inexact` to keep them).
- `uv.lock` always contains every extra; `uv sync` installs the requested
  subset.
- To place the environment elsewhere than `./.venv`, set
  `UV_PROJECT_ENVIRONMENT=/path/to/env` before `uv sync`.
- With a conda environment active, uv may pick that environment's Python.
  Deactivate conda first, or add `--python-preference only-managed`.

### Option 2: plain virtual environment with pip (or `uv pip`)

```bash
python3.12 -m venv /path/to/venv
source /path/to/venv/bin/activate
pip install -e .                 # core only
pip install -e ".[dev]"          # core + dev
```

`uv pip install -e ".[dev]"` works the same way (and faster) in any activated
environment. Neither reads `uv.lock`, so versions are resolved fresh. `uv pip`
applies the pins under `[tool.uv] constraint-dependencies` in
`pyproject.toml`; plain `pip` ignores them and installs the newest compatible
versions.

### Option 3: conda environment

Install the core dependencies from conda-forge, then pyClimExtremes itself
with pip:

```bash
conda create -n pyClimExtremes -c conda-forge --override-channels \
    python=3.12 pip numpy scipy netcdf4 matplotlib tqdm numba
conda activate pyClimExtremes
pip install -e .                 # or: pip install -e ".[dev]"
```

pip only adds what conda has not already installed. Versions are the newest
on conda-forge, not the ones in `uv.lock`; pin them in the `conda create`
command to match the lock. For GPU support in a conda environment, prefer
conda's CUDA packages (e.g. `conda install -c conda-forge numba-cuda
cuda-version=12`) over the pip extra.

### Pinned versions

`[tool.uv] constraint-dependencies` in `pyproject.toml` fixes package versions
for `uv lock` and `uv pip`. The pins only constrain versions; they do not add
packages to an install. Remove or relax a pin and run
`uv lock --upgrade-package <name>` to move that package.

### Checking an installation

```bash
python -c "from pyClimExtremes.indices import get_creatable_indices; get_creatable_indices(print_msg=True)"
```

## For developers

For a good developer loop, run tools in roughly this order:

1. **Formatters**: `black`, `isort`
2. **Linting / quick checks**: `ruff`
3. **Static types**: `mypy`
4. **Tests**: `pytest` (not yet implemented)
5. **Dead code**: `vulture`
6. **Complexity / maintainability**: `radon`

Settings are set in `pyproject.toml`.

### Formatting

Run Black and isort to keep the style consistent:

```{bash}
black src/
isort src/
```

### Linting

Ruff is a modern, fast linter that replaces most Flake8 + plugins:

```bash
ruff check src --fix
```


### Static type checking

We use `mypy` in a strict configuration to enforce type hints:

```bash
mypy src
```

### Dead code detection

To find **dead code** we use `vulture` which detects codesnippets that
are likely to be unused. **Always** double check before removing code.
Basic usage:

```bash
vulture src --min-confidence 80
```

### Code complexity and maintainability

`radon` measures code complexity and maintainability.
We use the results to decide **where to refactor**, not to auto-fix code.

Subcommands:

- `cc` – Cyclomatic complexity (branching complexity of functions/methods).
- `mi` – Maintainability index (overall ease of maintaining a file).

#### Cyclomatic complexity (`cc`)

Radon uses grades A–F:

- A (1–5): very simple
- B (6–10): simple
- C (11–20): moderate
- D (21–30): high
- E (31–40): very high
- F (41+): insane

We try to maintain **C or better**. For functions with high complexity (D–F):

- Split large functions into smaller ones.
- Replace deep nesting with early returns / guard clauses.
- Remove duplicated logic.
- Simplify complex conditionals (introduce named predicates / helper methods).

Example command (show all functions with grade ≥ C, with summaries and averages):

```bash
radon cc -a -s -n C src
```

#### Maintainability index (`mi`)

Maintainability index (MI):

- MI ≥ 85: high maintainability
- 65–85: moderate
- < 65: low

For low-MI files:

- They often contain long, complex functions and few comments.
- Focus on:
  - Extracting smaller units.
  - Adding docstrings / clarifying comments.
  - Removing dead or duplicate code (use `vulture` / clone detectors).

Example command (show files with maintainability below B):

```bash
radon mi -s -n B src
```