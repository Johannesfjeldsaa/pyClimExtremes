## getting started

```bash
conda create -n pyClimExtremes python=3.14.4
conda activate pyClimExtremes
pip install -e .
```
optionally you can include:
* gpu support by running `pip install -e ".[gpu_support]"`,
* development tools by running `pip install -e ".[dev]"`.

## For development

Code quality stuff:

### dead code detection

To find **dead code** we can use `vulture` library. The Basic usage is
```{bash}
vulture src/
```

### code complexity score

`Radon` is a Python tool to measure code complexity and maintainability,
not to auto-fix things. Example usage is to use the results to decide
where to refactor. Some subcommands:
* cc – Cyclomatic complexity (branching complexity of functions/methods).
* mi – Maintainability index (overall ease of maintaining a file).
* raw – Raw metrics (LOC, comments, etc).
* hal – Halstead metrics (operators/operands-based complexity).

#### cc

Radon uses grades A-F:
* A (1–5): very simple
* B (6–10): simple
* C (11–20): moderate
* D (21–30): high
* E (31–40): very high
* F (41+): insane

Here we try to maintain C or better. For functions with high complexity (D–F):
* Split large functions into smaller ones.
* Replace deep nesting with early returns/guard clauses.
* Remove duplicated logic.
* Simplify complex conditionals (introduce named predicates / helper methods).

```{bash}
radon cc -a -s -n C path/to/src
```

#### mi

Scores:
* MI ≥ 85: high maintainability
* 65–85: moderate
* < 65: low

For low MI files:
* They often contain long, complex functions plus few comments.
* Focus on:
    * Extracting smaller units.
    * Adding docstrings / clarifying comments.
    * Removing dead or duplicate code (use Vulture/jscpd).

```{bash}
radon mi -s -n B src/
```