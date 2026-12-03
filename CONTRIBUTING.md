# Contributing to phat-tails

## Questions and bug reports

Open an issue at https://github.com/rjskene/phat/issues. For a bug, include:

- the `phat-tails` version (`python -c "import phat; print(phat.__version__)"`),
  your Python version and operating system;
- a short script that shows the problem, with the data or a seed that
  reproduces it;
- what you expected and what you got, including the full traceback.

For a question about a fit, say which call you made (`junction`, `per_side`,
fixed shapes) and the sample size. The
[guide](https://phat.readthedocs.io/en/latest/guide.html) answers the most
common ones.

## Support

`phat-tails` is maintained by one person, on a best-effort basis. There is no
guaranteed response time.

Report a security issue through a private GitHub security advisory
(the "Security" tab of the repository, "Report a vulnerability"), not a
public issue.

## Development setup

Python 3.11 or later.

```bash
git clone https://github.com/rjskene/phat.git
cd phat
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Checks

These are the commands CI runs (`.github/workflows/ci.yml`). Run them before
opening a pull request.

```bash
ruff check src tests
mypy
pytest -p no:cacheprovider
```

CI also runs the core tests with only NumPy and SciPy installed
(`pip install . pytest`); see the `core-only` job for the file list.

The documentation is built on Read the Docs, not in CI. To build it locally:

```bash
pip install -e ".[docs]"
python -m sphinx -b html docs docs/_build/html
```

The notebooks need [pandoc](https://pandoc.org/installing.html) on the path.

## Conventions

- A change in behaviour needs a test.
- Every change in behaviour gets an entry in `CHANGELOG.md`, under
  "Unreleased".
- Numbers in the documentation must come from committed outputs: a notebook
  cell output, or a file committed under `docs/`. Do not type numbers by hand.
  The one exception is the results of the author's analysis reported on the
  Evidence pages (and cited from the guide and the README), which come from
  analysis scripts outside the package.
- Notebooks are committed with their outputs. The docs build never executes
  them (`nbsphinx_execute = 'never'`), so re-run a notebook yourself and commit
  the result when its code or the package's output changes.
- Documentation sources are reStructuredText (`.rst`) and notebooks (`.ipynb`).
