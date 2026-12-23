<!-- diataxis: how-to -->
<!-- status: implemented -->

# Contributing to pyhs3

Contributions to pyhs3 are welcome. Follow these steps to get a change from your
fork into the project. Each step links to the page with the details.

See the
[Scientific Python Developer Guide](https://learn.scientific-python.org/development/)
for a detailed description of best practices for developing scientific packages.

## 1. Set Up

You need Git, a GitHub account and [pixi](https://pixi.prefix.dev/latest/).

```bash
git clone https://github.com/YOUR-USERNAME/pyhs3.git
cd pyhs3
pixi install --all  # Every environment, each with pyhs3 in editable mode
pixi run pre-commit-install  # Git hooks, run through prek
```

[Development](development.rst) lists the environments and tasks.

Without pixi, use Python 3.12 or higher and install pyhs3 with its `dev`, `test`
and `docs` extras:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e .[dev,test,docs]
```

This environment doesn't include ROOT, Graphviz, pytest-xdist or the linters.
Install [prek](https://github.com/j178/prek) or pre-commit separately and run
`prek install` or `pre-commit install` to set up the hooks.

## 2. Make Your Change

1. Create a branch named by the kind of change:
   - `feat/feature-name` for new features
   - `fix/bug-description` for bug fixes
   - `docs/documentation-topic` for documentation changes
   - `refactor/refactoring-description` for refactoring
2. Write a failing test first, then the code that makes it pass. Every change
   needs tests; [Testing](testing.rst) describes what kinds and how to write
   them.
3. Add type hints to new code and a Google-style docstring (`Args:`, `Returns:`,
   `Raises:`) to every public class, function and method:

   ```python
   from __future__ import annotations


   def calculate_logpdf(x: float, mean: float, sigma: float) -> float:
       """Calculate log PDF of a Gaussian distribution."""
       ...
   ```

4. Update the documentation the change affects.

To add a distribution or function to pyhs3, follow the steps under "Extension
Points" in [Architecture](architecture.rst).

## 3. Check Your Change

Run the main checks CI runs before you push:

```bash
pixi run -e py312 test  # Quick tests
pixi run lint  # prek hooks (ruff, mypy, prettier, ...) and pylint
pixi run check-docstrings  # Docstrings present
pixi run docs-build -W  # Documentation, warnings as errors
```

CI also runs the slow and pydot tests on several Python versions and platforms;
the Continuous Integration section of [Testing](testing.rst) lists every job.

## 4. Commit

Write commit messages in the
[Conventional Commits](https://www.conventionalcommits.org/) form:

- `feat: add new distribution type`
- `fix: correct parameter ordering in histogram`
- `docs: update contributing guide`
- `test: add tests for composite distributions`
- `refactor: simplify parameter validation`
- `style: format code with ruff`
- `chore: update dependencies`

Make each commit small and focused on one logical change, explain _why_ the
change was made and not just _what_ changed, and commit often. Keep large files
and secrets out of commits.

## 5. Open a Pull Request

Push to your fork and open a pull request:

- Provide a clear description of what your PR does
- Reference any related issues
- Include examples or use cases if applicable
- Ensure CI passes before requesting review
- Keep PRs focused on a single feature or fix

During review, address every comment, push back with technical reasoning if you
disagree, and keep the discussion patient and respectful.

## Getting Help

- Open a [discussion](https://github.com/scipp-atlas/pyhs3/discussions) for
  questions
- Check existing [issues](https://github.com/scipp-atlas/pyhs3/issues) for
  similar problems
- Review the [architecture](architecture.rst) guide to understand the codebase
  structure

Please read and follow the [Code of Conduct](CODE_OF_CONDUCT.md). The project is
committed to providing a welcoming and inclusive environment for all
contributors.
