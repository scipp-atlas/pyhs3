Testing Guide
=============

This guide explains why pyhs3's tests look the way they do, how you run and
write them, and the markers, coverage reports and CI checks that apply.

.. diataxis: explanation
.. status: implemented

Testing Philosophy
------------------

pyhs3 is developed test first:

1. **Write a failing test** that validates the desired functionality
2. **Run the test** to confirm it fails as expected
3. **Write minimal code** to make the test pass
4. **Run the test** to confirm success
5. **Refactor** if needed while keeping tests green

Test Requirements
~~~~~~~~~~~~~~~~~

Every change that adds or changes behavior comes with three kinds of test:

- Unit tests for individual components
- Integration tests for component interactions
- End-to-end tests with real data

A change ships without tests only when a maintainer explicitly agrees to it
for that change.

Numerical results are checked against independent implementations where one
exists: the HistFactory, modifier and interpolation tests compare with pyhf
(for example ``tests/test_hifa_pyhf.py`` and
``tests/test_histfactory_interpolations.py``), and the HS3TestSuite checks
pyhs3 against reference values computed by RooFit (see
`HS3TestSuite Conformance`_).

Test Output Standards
~~~~~~~~~~~~~~~~~~~~~

Test output must be pristine to pass:

- No unexpected warnings: ``pyproject.toml`` sets ``filterwarnings =
  ["error"]``, so an unexpected warning fails the test that raises it
- No error messages in logs, unless the test checks for them
- All expected log messages are captured and tested

Mocking Policy
~~~~~~~~~~~~~~

End-to-end tests never use mocks: they load real workspaces and call the real
API. Unit tests may mock an external dependency, for example to simulate an
optional package that isn't installed.

.. diataxis: how-to
.. status: implemented

Running Tests
-------------

The test tasks live in the ``py312``, ``py313`` and ``py314`` pixi environments
and their ``-jax`` variants (see "Environments" in :doc:`development`). Name
the environment with ``-e``.

Basic Test Execution
~~~~~~~~~~~~~~~~~~~~

Run the quick tests, which skip the ``slow`` and ``pydot`` tests:

.. code-block:: bash

   pixi run -e py312 test

Run the quick tests with a coverage report in the terminal and in
``htmlcov/``:

.. code-block:: bash

   pixi run -e py312 test-cov

Run every test, including ``slow`` and ``pydot`` tests, with coverage:

.. code-block:: bash

   pixi run -e py312 test-all

Pass extra arguments to pytest after the task name, for example to run one
file or one test:

.. code-block:: bash

   pixi run -e py312 test tests/test_distributions.py -v
   pixi run -e py312 test tests/test_distributions.py::TestProductDist
   pixi run -e py312 test --lf  # rerun only the tests that failed last time

Run the tests on another Python version by naming its environment, for example
``-e py313`` or ``-e py314``. Run the tests that need JAX in a ``-jax``
environment; the plain environments skip them:

.. code-block:: bash

   JAX_PLATFORMS=cpu pixi run -e py312-jax test

Parallel Test Execution
~~~~~~~~~~~~~~~~~~~~~~~

The ``pixi`` test tasks (``test``, ``test-cov``, ``test-all``) run with
``pytest-xdist`` (``-n auto``), one worker per CPU core:

.. code-block:: bash

   pixi run -e py312 test

Run the quick tests in a single process, or override the worker count:

.. code-block:: bash

   pixi run -e py312 test-serial
   pixi run -e py312 test -n 4
   pixi run -e py312 test -n 0

Workers share PyTensor's compile cache (its ``compiledir``), so the first run after a clean cache
compiles functions under a file lock and gains less from parallelism than later
runs do.

Running Doctests
~~~~~~~~~~~~~~~~

Run the doctests in the docstrings of ``src/pyhs3``, and the doctests in
``README.rst`` and ``docs/``:

.. code-block:: bash

   pixi run -e py312 test-docstrings
   JAX_PLATFORMS=cpu pixi run -e py312-jax test-docs

Some documentation examples use JAX, so run ``test-docs`` in a ``-jax``
environment.

Using hatch
~~~~~~~~~~~

If you use hatch instead of pixi, its default environment installs the
``test`` extra and defines two scripts. Run the tests, then the doctests in
``src/pyhs3``:

.. code-block:: bash

   hatch run test
   hatch run doctest

HS3TestSuite Conformance
~~~~~~~~~~~~~~~~~~~~~~~~

The `HS3TestSuite <https://github.com/hep-statistics-serialization-standard/HS3TestSuite>`_
holds HS3 documents with reference values computed by RooFit, and
`HS3TestSuiteCode <https://github.com/hep-statistics-serialization-standard/HS3TestSuiteCode>`_
holds the runner that checks a backend against them. ROOT doesn't run during
these tests. The runner loads pyhs3 through ``tests/hs3testsuite_pyhs3_backend.py``.

``tests/hs3testsuite/pin.json`` pins both: the fixtures by a tag such as
``hs3-0.3-r1`` (a fixed revision that never moves) and its commit, and the
runner by a commit. To run the pinned revision locally:

.. code-block:: bash

   git clone --branch hs3-0.3-r1 \
       https://github.com/hep-statistics-serialization-standard/HS3TestSuite.git \
       /tmp/hs3suite
   git clone https://github.com/hep-statistics-serialization-standard/HS3TestSuiteCode.git \
       /tmp/hs3suite-runner
   git -C /tmp/hs3suite-runner checkout --detach 5ce0f48a9460199bbb3079ba793cb34606fcaecf
   HS3TESTSUITE_ROOT=/tmp/hs3suite HS3TESTSUITE_RUNNER_ROOT=/tmp/hs3suite-runner \
       pixi run -e py312 test-hs3suite

Without both variables, ``tests/test_hs3testsuite.py`` is skipped. Each check of
the suite is one test. A check listed in
``tests/hs3testsuite/known_failures.json``, with its reason, is a strict
expected failure: it fails the run if it starts passing, so the list stays
current.

To move to a newer tag, update ``pin.json``, the two checkout refs of the
``hs3testsuite`` job in ``.github/workflows/ci.yml`` and the commands above, run
the tests, and update ``known_failures.json`` from the result. Do this in its
own pull request, and review every check that changed between passing and
failing.

Troubleshooting Test Runs
~~~~~~~~~~~~~~~~~~~~~~~~~

**Tests pass locally but fail in CI**
   - Run ``pixi run pre-commit`` and fix what it reports
   - Check the failing job's operating system and Python version in the CI
     log, and rerun in the matching environment (for example ``-e py314``)
   - Check that every new dependency is in ``pyproject.toml`` and
     ``pixi.toml``

**A test fails only under xdist**
   - Rerun it with ``pixi run -e py312 test-serial`` to rule out an
     interaction between workers

**Coverage report shows a gap**
   - Add tests for the lines listed as missing by ``test-cov``

**Flaky tests**
   - Seed every random number generator explicitly
   - Avoid tests that depend on external services or timing

.. diataxis: how-to
.. status: implemented

Writing Tests
-------------

Test File Structure
~~~~~~~~~~~~~~~~~~~

Tests live in ``tests/``, one file per area of the code, with test workspaces
in data directories next to them. For example:

.. code-block:: text

   tests/
   ├── conftest.py                # --runslow, --runpydot and the datadir fixture
   ├── test_distributions.py      # Unit tests for distributions
   ├── test_functions.py          # Unit tests for functions
   ├── test_workspace.py          # Workspace loading and validation
   ├── test_histfactory.py        # HistFactory distributions
   ├── test_realworld.py          # End-to-end tests with real workspaces
   └── test_histfactory/          # Test data directory
       ├── simplemodel_uncorrelated-background_hifa.json
       └── simplemodel_uncorrelated-background_hs3.json

Put unit tests and integration tests in separate files.

Test Naming Conventions
~~~~~~~~~~~~~~~~~~~~~~~

- **Test files**: Must start with ``test_`` (e.g., ``test_distributions.py``)
- **Test classes**: Use descriptive names (e.g., ``TestGaussianDistribution``, ``TestDiHiggsIssue41Workspace``)
- **Test functions**: Must start with ``test_`` (e.g., ``test_gaussian_pdf_evaluation``)

Unit Tests
~~~~~~~~~~

Test individual components in isolation:

.. code-block:: python

   from __future__ import annotations

   import pytest
   import pyhs3
   from pyhs3.distributions import GaussianDist


   class TestGaussianDistribution:
       """Unit tests for Gaussian distribution."""

       def test_gaussian_pdf_at_mean(self):
           """Test that PDF is maximized at the mean."""
           dist = GaussianDist(name="gauss", x="x", mean="mu", sigma="sigma")
           # Test implementation...

       def test_model_needs_a_target(self):
           """Test that building a model without a target raises an error."""
           ws = pyhs3.Workspace(metadata={"hs3_version": "0.3"})
           with pytest.raises(ValueError):
               ws.model()

Integration Tests
~~~~~~~~~~~~~~~~~

Test interactions between components:

.. code-block:: python

   from __future__ import annotations

   import pyhs3
   from pyhs3.distributions import GaussianDist
   from pyhs3.domains import ProductDomain
   from pyhs3.parameter_points import ParameterSet, ParameterPoint


   class TestWorkspaceIntegration:
       """Integration tests for workspace operations."""

       def test_workspace_model_creation(self):
           """Test creating a model from workspace."""
           ws = pyhs3.Workspace(
               metadata={"hs3_version": "0.3"},
               distributions=[GaussianDist(name="model", x="x", mean="mu", sigma="sigma")],
               parameter_points=[
                   ParameterSet(
                       name="default",
                       parameters=[
                           ParameterPoint(name="x", value=0.0),
                           ParameterPoint(name="mu", value=0.0),
                           ParameterPoint(name="sigma", value=1.0),
                       ],
                   )
               ],
               domains=[ProductDomain(name="default_domain", axes=[])],
           )
           model = ws.model(domain="default_domain", parameter_set="default")
           assert len(model.parameters) == 3

End-to-End Tests
~~~~~~~~~~~~~~~~

Test with real data and complete workflows. The ``datadir`` fixture
(``tests/conftest.py``) copies the data directory named after the test module,
for example ``tests/test_histfactory/`` for ``tests/test_histfactory.py``, into
a temporary directory and returns its path, so the test doesn't depend on the
working directory:

.. code-block:: python

   from __future__ import annotations

   import pyhs3


   # In tests/test_histfactory.py, so datadir copies tests/test_histfactory/
   class TestSimpleModelUncorrelatedBackground:
       """End-to-end tests with real data."""

       def test_histfactory_workspace_loading(self, datadir):
           """Test loading a real HistFactory workspace."""
           ws = pyhs3.Workspace.load(
               datadir / "simplemodel_uncorrelated-background_hs3.json"
           )
           model = ws.model("simPdf_obsData")

           # Validate against expected results
           assert model is not None
           # Run full PDF evaluation...

Test Data
~~~~~~~~~

For integration and end-to-end tests:

- **Use external test data repositories** like ``scikit-hep-testdata`` when possible
- **Store small test files** in ``tests/test_*/`` directories
- **Never commit large files** to the repository

Marking Slow and pydot Tests
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Mark a test that takes significant time to run with ``slow``, and a test that
needs pydot and the Graphviz ``dot`` executable with ``pydot`` (see
`Test Markers`_):

.. code-block:: python

   import pytest


   @pytest.mark.slow
   def test_large_scale_optimization():
       """Test that runs for several seconds."""
       ...


   @pytest.mark.pydot
   def test_graph_visualization():
       """Test that requires pydot for graph rendering."""
       ...

Capturing Expected Errors
~~~~~~~~~~~~~~~~~~~~~~~~~

If your code is expected to log errors, capture them in tests:

.. code-block:: python

   import pytest
   import logging


   def test_expected_error_logging(caplog):
       """Test that expected errors are logged correctly."""
       with caplog.at_level(logging.ERROR):
           # Code that logs an error
           ...

       assert "Expected error message" in caplog.text

Fixtures
~~~~~~~~

Use pytest fixtures for common test setup:

.. code-block:: python

   import pytest
   from pyhs3 import Workspace
   from pyhs3.domains import ProductDomain


   @pytest.fixture
   def simple_workspace():
       """Create a simple workspace for testing."""
       return Workspace(
           metadata={"hs3_version": "0.3"},
           distributions=[...],
           domains=[ProductDomain(name="default_domain", axes=[])],
       )


   def test_with_fixture(simple_workspace):
       """Test using the fixture."""
       model = simple_workspace.model(domain="default_domain")
       assert model is not None

Parametrized Tests
~~~~~~~~~~~~~~~~~~

Test multiple cases with one function. Compare floating-point results with a
tolerance:

.. code-block:: python

   import pytest


   @pytest.mark.parametrize(
       "value,expected",
       [
           (0.0, 1.83787706),
           (1.0, 2.83787706),
           (-1.0, 2.83787706),
       ],
   )
   def test_twice_nll_values(value, expected):
       """Test -2 log L of a unit Gaussian for various inputs."""
       # Test implementation, comparing with pytest.approx(expected)...

Mocking
~~~~~~~

In a unit test, mock an external dependency with ``unittest.mock`` (see
`Mocking Policy`_ for where mocks are not allowed):

.. code-block:: python

   from unittest.mock import Mock, patch


   def test_with_mock():
       """Test with mocked external dependency."""
       with patch("external_module.function") as mock_func:
           mock_func.return_value = 42
           # Test implementation...

Writing Doctests
~~~~~~~~~~~~~~~~

Add examples to docstrings in the ``Examples`` section, written as ``>>>``
lines with the expected output below them. For the function below, the
section holds the line ``>>> calculate_nll(-0.5)`` followed by ``0.5``; the
skeleton shows it as ``...`` because the doctest runner would otherwise run it
as part of this page:

.. code-block:: python

   def calculate_nll(logpdf: float) -> float:
       """Calculate the negative log-likelihood from a log PDF value.

       Args:
           logpdf: The log probability density function value.

       Returns:
           The negative log-likelihood, ``-logpdf``.

       Examples:
           ...
       """
       return -logpdf

In ``docs/``, write examples as ``>>>`` lines inside a ``.. doctest::``
directive. The doctest runner executes every ``>>>`` line of a ``.rst`` file,
whatever directive holds it, and nothing else: a ``.. code-block::`` without
``>>>`` lines is never run. ``.. testsetup::`` blocks are ignored by
this runner, so write any setup as ``>>>`` lines too.

.. diataxis: reference
.. status: implemented

Test Markers
------------

``pyproject.toml`` registers three markers and runs pytest with
``--strict-markers``, so any other marker is an error. ``tests/conftest.py``
skips ``slow`` and ``pydot`` tests unless you pass the matching option; an
``llvm`` test carries its own ``skipif`` and runs wherever the backend is
installed:

.. list-table::
   :header-rows: 1

   * - Marker
     - Meaning
     - Option that runs it
   * - ``slow``
     - Takes significant time to run
     - ``--runslow`` (``test-slow``, ``test-all``)
   * - ``pydot``
     - Needs pydot and the Graphviz ``dot`` executable
     - ``--runpydot`` (``test-pydot``, ``test-all``)
   * - ``llvm``
     - Needs PyTensor's LLVM backend, in no PyTensor release yet
     - none; ``-m llvm`` selects them (the optional **LLVM backend** CI job)

Other pytest settings in ``pyproject.toml``: warnings are errors
(``filterwarnings = ["error"]``), an unexpected pass of an ``xfail`` test fails
(``xfail_strict = true``), and ``--strict-config`` rejects unknown settings.

.. diataxis: reference
.. status: implemented

Coverage Requirements
---------------------

Line and branch coverage must stay at 100%. CI uploads coverage and test
results to Codecov for every ``Checks`` job, and Codecov merges the uploads,
so a line that only one environment reaches (for example a JAX code path)
counts as covered. ``codecov.yml`` sets two checks on every pull request:
``codecov/project`` fails if total coverage drops below 100%, and
``codecov/patch`` fails if any changed line or branch is uncovered.

A local ``test-cov`` run skips the slow and ``pydot`` tests and runs in a
single environment, so it can report less than 100% for code that CI covers.

``test-cov`` writes a terminal report and an HTML report to ``htmlcov/``;
open ``htmlcov/index.html`` to browse it.

.. diataxis: reference
.. status: implemented

Continuous Integration
----------------------

``.github/workflows/ci.yml`` runs these jobs on every pull request and on
pushes to ``main``:

- **Format**: ``pixi run pre-commit --hook-stage manual`` (ruff, ty,
  prettier, rstcheck and the other prek hooks) and ``pixi run pylint``
- **Build package**: ``pixi run build-check``
- **Checks**: ``test-all`` on Python 3.12, 3.13 and 3.14 on Linux and Windows,
  and on Python 3.14 on macOS; a ``py314-jax`` job on Linux also runs
  ``test-docs`` and ``test-docstrings``
- **HS3TestSuite conformance**: ``test-hs3suite`` in ``py312`` against the
  pinned suite (see `HS3TestSuite Conformance`_)
- **LLVM backend** (optional, ``continue-on-error``): installs PyTensor from
  its main branch and the ``pytensor-llvm`` wheel that PyTensor's CI built for
  the same commit, with pip, and runs the ``llvm`` tests; its failure does not
  fail the workflow

``.github/workflows/docs.yml`` checks docstrings (``check-docstrings``), checks
links (``docs-linkcheck``), builds the documentation with warnings as errors
(``docs-build -W``) and deploys it to GitHub Pages.
