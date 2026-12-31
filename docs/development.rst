Development Workflow
====================

This guide covers the day-to-day development workflow for pyhs3: the pixi
environments and tasks, the git hooks, the linters and type checker, and the
documentation build. :doc:`testing` covers running and writing tests, and
:doc:`CONTRIBUTING` covers the steps from a fork to a merged pull request.

.. diataxis: how-to
.. status: implemented

Day-to-Day Workflow
-------------------

Install pixi by following the instructions at https://pixi.prefix.dev/latest/.

Setting Up the Environments
~~~~~~~~~~~~~~~~~~~~~~~~~~~

After cloning the repository, install the environments:

.. code-block:: bash

   pixi install --all

Each environment installs pyhs3 from your checkout in editable mode, so your
changes to ``src/pyhs3`` take effect without reinstalling. ``pixi install``
without ``--all`` installs only the default environment. pixi also installs an
environment the first time a task runs in it.

Running Tasks
~~~~~~~~~~~~~

List the tasks:

.. code-block:: bash

   pixi task list

Run a task with ``pixi run``. A task defined in one environment runs there
automatically; for a task that several environments define, such as the test
tasks, name the environment with ``-e``:

.. code-block:: bash

   pixi run lint
   pixi run docs-build
   pixi run -e py312 test

Pass additional arguments after the task name:

.. code-block:: bash

   pixi run -e py312 test tests/test_distributions.py -v
   pixi run pylint --output-format=json

`Tasks`_ lists every task, its environments and what it runs.

Setting Up the Git Hooks
~~~~~~~~~~~~~~~~~~~~~~~~

Install the git hooks, which run before each commit:

.. code-block:: bash

   pixi run pre-commit-install

The hooks run through prek, which reads ``.pre-commit-config.yaml``. pixi
installs prek, and prek installs the tool each hook calls the first time the
hook runs, so you don't need to install them separately.

Running the Hooks
~~~~~~~~~~~~~~~~~

Run every hook on every file:

.. code-block:: bash

   pixi run pre-commit

Run the hooks on the files you changed:

.. code-block:: bash

   pixi run -e dev prek run --files path/to/file.py

Run every linter, prek hooks and pylint together:

.. code-block:: bash

   pixi run lint

CI also runs the hooks of the ``manual`` stage (``pixi run pre-commit
--hook-stage manual``) and pylint; run both before pushing to match it.

Working with the Hooks
~~~~~~~~~~~~~~~~~~~~~~

Let the hooks handle imports and formatting:

1. Make your code changes
2. Add new imports if needed (don't remove unused imports manually)
3. Commit your changes
4. The hooks:

   - Remove unused imports
   - Sort imports
   - Format code
   - Fix other issues

5. If a hook changed files, re-add them and commit again:

   .. code-block:: bash

      git add file1 file2
      git commit -m "your message"

Linting and Formatting with ruff
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

ruff is the linter and formatter. The rules it enables are in
``pyproject.toml``. It runs with the hooks; to run it by hand in the ``dev``
environment:

.. code-block:: bash

   # Check code
   pixi run -e dev ruff check src/pyhs3 tests

   # Auto-fix issues
   pixi run -e dev ruff check --fix src/pyhs3 tests

   # Format code
   pixi run -e dev ruff format src/pyhs3 tests

Type Checking with ty
~~~~~~~~~~~~~~~~~~~~~

ty runs as a hook on the package under ``src``, with every rule enabled except
the ones ``pyproject.toml`` turns off, each with its reason. The hook runs ty
through ``uv check``, which installs pyhs3 with its ``jax``, ``graph`` and
``plot`` extras into a temporary environment so that ty resolves their imports;
it needs network access. To run the hook by hand:

.. code-block:: bash

   pixi run -e dev prek run ty --all-files

Building Documentation
~~~~~~~~~~~~~~~~~~~~~~

Build the HTML documentation into ``docs/_build/html``:

.. code-block:: bash

   pixi run docs-build

``docs-build`` first downloads the ROOT Doxygen tag file that the
documentation links against, so it needs network access. CI builds with
warnings as errors; do the same before pushing:

.. code-block:: bash

   pixi run docs-build -W

Build and serve with live reload while you edit:

.. code-block:: bash

   pixi run docs-watch

This builds the documentation, starts a local web server, opens your browser
and rebuilds when a file in ``docs/`` changes. To serve a static build
instead, run ``pixi run docs-serve``. Remove build artifacts with
``pixi run docs-clean``.

Documentation sources are in ``docs/``. :doc:`testing` covers running their
doctests.

Setting Up Your Editor
~~~~~~~~~~~~~~~~~~~~~~

In VS Code, install the Python, Pylance, Ruff and ty extensions, and set Ruff
as the Python formatter in your settings:

.. code-block:: json

   {
     "[python]": {
       "editor.defaultFormatter": "charliermarsh.ruff",
       "editor.formatOnSave": true
     }
   }

In PyCharm:

1. Enable ruff as external tool
2. Configure ty as external tool
3. Enable pytest as test runner
4. Set up prek as file watcher

Point either editor at the interpreter of a pixi environment, for example
``.pixi/envs/dev/bin/python``.

When the Hooks Fail
~~~~~~~~~~~~~~~~~~~

If the hooks fail:

1. **Read the error message**: it names the hook and the problem
2. **Let hooks fix issues**: many hooks fix the files themselves
3. **Re-add and re-commit**: after a hook fixes files, stage them again
4. **Check for conflicts**: unstaged changes can conflict with a hook's fixes

Common issues:

- **Import sorting**: Let ruff handle it
- **Formatting**: Let ruff format handle it
- **Type errors**: Fix ty errors before committing
- **Trailing whitespace**: Auto-fixed by hooks

When ty Reports Errors
~~~~~~~~~~~~~~~~~~~~~~

If ty reports type errors:

1. Add missing type hints
2. Keep ``from __future__ import annotations`` at the top of every file; ruff
   adds it if it is missing
3. Import types from ``typing`` module
4. Use ``Any`` sparingly for truly dynamic types
5. Suppress a false positive on its line with ``# ty: ignore[rule-name]``,
   naming the rule
6. Check the ty documentation: https://docs.astral.sh/ty/

When CI Fails but Local Checks Pass
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If CI fails but your local checks pass:

1. **Check the CI logs** on GitHub
2. **Look for platform-specific issues** (Windows vs Linux vs macOS)
3. **Verify all dependencies** are in ``pyproject.toml`` and ``pixi.toml``
4. **Run the hooks**: ``pixi run pre-commit``
5. **Run the same checks as CI**: ``pixi run -e py312 test-all`` and the
   commands listed under "Continuous Integration" in :doc:`testing`

For failing tests, see :doc:`testing`.

When the Documentation Fails to Build
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If documentation fails to build:

1. **Check Sphinx warnings**: CI treats warnings as errors
2. **Verify reStructuredText syntax**: ``rstcheck`` runs with the hooks
3. **Test locally**: ``pixi run docs-build -W``
4. **Check for broken links**: ``pixi run docs-linkcheck``
5. **Validate cross-references**: ``docs-build`` runs Sphinx in nitpicky mode
   (``-n``), so it warns on every reference that doesn't resolve

When an Environment Is Broken
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If you have dependency or environment issues:

1. **Reinstall with pixi**:

   .. code-block:: bash

      pixi clean
      pixi install --all

2. **Update pixi**:

   .. code-block:: bash

      pixi self-update

3. **Clear caches**:

   .. code-block:: bash

      rm -rf .pytest_cache .ruff_cache
      rm -rf docs/_build
      pixi clean cache

.. diataxis: reference
.. status: implemented

Environments and Tasks
----------------------

Environments
~~~~~~~~~~~~

``pixi.toml`` defines these environments:

.. list-table::
   :header-rows: 1

   * - Environment
     - Contents
   * - ``default``
     - pyhs3 and its runtime dependencies
   * - ``py312``, ``py313``, ``py314``
     - Python 3.12, 3.13 or 3.14 with the test dependencies (pytest,
       pytest-xdist, pyhf, scikit-hep-testdata, pydot and Graphviz; ROOT on
       Linux only)
   * - ``py312-jax``, ``py313-jax``, ``py314-jax``
     - The matching test environment plus JAX (not available on Windows)
   * - ``docs``
     - Sphinx and its extensions, with JAX and plotting
   * - ``dev``
     - prek, pylint, ty, ruff and the build tools, with JAX and plotting

Tasks
~~~~~

``pixi task list`` prints the current list.

.. list-table::
   :header-rows: 1

   * - Task
     - Environments
     - Runs
   * - ``test``
     - ``py3xx``, ``py3xx-jax``
     - ``pytest -n auto -m 'not slow and not pydot'``
   * - ``test-serial``
     - ``py3xx``, ``py3xx-jax``
     - ``pytest -m 'not slow and not pydot'``
   * - ``test-cov``
     - ``py3xx``, ``py3xx-jax``
     - ``test`` with ``--cov=pyhs3``, terminal and HTML reports
   * - ``test-slow``
     - ``py3xx``, ``py3xx-jax``
     - ``pytest --runslow``
   * - ``test-pydot``
     - ``py3xx``, ``py3xx-jax``
     - ``pytest --runpydot``
   * - ``test-all``
     - ``py3xx``, ``py3xx-jax``
     - ``pytest -n auto --runslow --runpydot --cov=pyhs3``
   * - ``test-docstrings``
     - ``py3xx``, ``py3xx-jax``
     - ``pytest --doctest-modules src/pyhs3``
   * - ``test-docs``
     - ``py3xx``, ``py3xx-jax``
     - ``pytest README.rst docs``
   * - ``test-hs3suite``
     - ``py3xx``, ``py3xx-jax``
     - ``pytest tests/test_hs3testsuite.py -ra``
   * - ``docs-build``
     - ``docs``
     - ``docs-fetch-root-tag``, then ``sphinx-build -n -T -b html docs docs/_build/html``
   * - ``docs-fetch-root-tag``
     - ``docs``
     - Downloads the ROOT Doxygen tag file
   * - ``docs-watch``
     - ``docs``
     - ``sphinx-autobuild`` with live reload, opening a browser
   * - ``docs-serve``
     - ``docs``
     - ``docs-build``, then ``python -m http.server`` on the build
   * - ``docs-linkcheck``
     - ``docs``
     - ``lychee docs/``
   * - ``docs-clean``
     - ``docs``
     - Removes ``docs/_build``
   * - ``docs-api``
     - ``docs``
     - ``sphinx-apidoc`` into ``docs/api/``
   * - ``check-docstrings``
     - ``docs``
     - ``pydocstyle src/pyhs3/``
   * - ``pre-commit``
     - ``dev``
     - ``prek run --all-files``
   * - ``pre-commit-install``
     - ``dev``
     - ``prek install``
   * - ``pre-commit-update``
     - ``dev``
     - ``prek update``
   * - ``pylint``
     - ``dev``
     - ``pylint pyhs3``
   * - ``build``
     - ``dev``
     - ``build-clean``, then ``python -m build``
   * - ``build-check``
     - ``dev``
     - ``build``, then ``twine check --strict ./dist/*``
   * - ``build-clean``
     - ``dev``
     - Removes ``build`` and ``dist``
   * - ``lint``
     - (composite)
     - ``pre-commit`` and ``pylint``
   * - ``check``
     - (composite)
     - ``lint`` and ``test``
   * - ``check-all``
     - (composite)
     - ``lint`` and ``test-all``
