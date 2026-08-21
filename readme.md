## getting started

```bash
conda create -n pyClimExtremes python=3.14.4
conda activate pyClimExtremes
pip install -e .
```
optionally you can include:
* gpu support by running `pip install -e ".[gpu_support]"`,
* development tools by running `pip install -e ".[dev]"`.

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

To find **dead code** we use `vulture`. Basic usage:

```bash
vulture src --min-confidence 80
```

### Code complexity and maintainability

`radon` measures code complexity and maintainability. We use the results to decide **where to refactor**, not to auto-fix code.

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