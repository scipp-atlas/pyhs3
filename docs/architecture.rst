Architecture Overview
=====================

This guide gives contributors a map of the pyhs3 codebase: what each part is
responsible for and where to look for it. It deliberately stays at the level of
modules and concepts. For the individual classes, parameters and supported
types, see :doc:`/reference/api`, which is generated from the docstrings and so
stays current.

.. diataxis: explanation
.. status: implemented

How the Codebase Fits Together
------------------------------

Project Goals
~~~~~~~~~~~~~

pyhs3 is a pure-Python implementation of the HS3 (HEP Statistics
Serialization Standard) specification that:

- Deserializes HS3 JSON to Python objects
- Builds computational graphs using PyTensor for automatic differentiation
- Evaluates statistical models with vectorized tensor operations
- Supports complex statistical models from particle physics (e.g., HistFactory)

Core Concepts
~~~~~~~~~~~~~

The architecture follows the HS3 specification structure.

Workspace
^^^^^^^^^

The ``Workspace`` (``src/pyhs3/workspace.py``) is the top-level container that
holds all components of a statistical analysis: metadata, distributions,
functions, domains, parameter points, data, likelihoods and analyses. Each
component kind has its own module or package under ``src/pyhs3/`` (for example
``domains.py``, ``parameter_points.py``, ``data.py``, ``likelihoods.py``,
``analyses.py``).

Model
^^^^^

The ``Model`` (``src/pyhs3/model/core.py``) is built from a ``Workspace`` for a
given analysis or likelihood and holds the symbolic PyTensor graph of the
model. The other modules of ``src/pyhs3/model/`` do the work of its stages:
``graph.py`` builds the graph (``GraphBuilder``), ``log_prob.py`` the joint
log-probability, ``generate.py`` the expected and toy data, and ``summary.py``
the summaries of a built model. It evaluates individual distributions, holds the symbolic joint
log-probability of a likelihood as ``Model.log_prob``, and compiles the
negative log-likelihood for minimizers with ``compile_nll()``, which returns a
``CompiledNLL`` (``src/pyhs3/compiled.py``) whose ``value``, ``grad`` and
``value_and_grad`` methods take the vector of parameter values. A model's parameter point, domain bounds and
parameters of interest come from ``src/pyhs3/parameter_context.py``.
:doc:`/reference/api` documents each of these.

Distributions
^^^^^^^^^^^^^

Distributions represent probability densities. The abstract base classes live
in ``src/pyhs3/distributions/core.py``, except ``BatchableDistribution``, which
lives with the code that batches a family's members in
``src/pyhs3/distributions/batching.py``; concrete types are grouped by theme in
the other modules of ``src/pyhs3/distributions/``, with HistFactory in its own
subpackage. :doc:`defining_components` describes the methods a distribution
implements and how they combine into the main and extended likelihood terms.

Functions
^^^^^^^^^

Functions provide parameterized transformations and calculations. The base
classes live in ``src/pyhs3/functions/core.py`` and the concrete types in the
other modules of ``src/pyhs3/functions/``.

Normalization and JAX
^^^^^^^^^^^^^^^^^^^^^

``src/pyhs3/normalization.py`` computes the normalization integral of a
distribution over a bounded observable by Gauss-Legendre quadrature, the
numerical fallback when the distribution provides no analytic
``normalization_expression()`` (see :doc:`/explanation/normalization`). ``src/pyhs3/transpile.py`` converts a PyTensor
expression into a JAX function, for the optional ``jax`` extra.

Project Structure
~~~~~~~~~~~~~~~~~

.. code-block:: text

   pyhs3/
   ├── src/pyhs3/        # Source code; one module or package per HS3 component
   │   ├── distributions/
   │   ├── functions/
   │   ├── hifa/         # pyhf (HiFa) JSON conversion
   │   ├── cli/          # The pyhs3 command-line interface
   │   └── typing/       # Shared type aliases
   ├── tests/            # Test suite and test workspaces
   ├── docs/             # This documentation (Sphinx)
   ├── pyproject.toml    # Package metadata, dependencies, tool configuration
   └── pixi.toml         # Development environments and tasks

The dependencies are declared in ``pyproject.toml``; :doc:`development`
describes the development environments.

Data Flow
~~~~~~~~~

The typical flow through pyhs3:

1. **Deserialization**

   .. code-block:: python

      import pyhs3

      # HS3 JSON → Pydantic models
      ws = pyhs3.Workspace(**json_data)

2. **Validation**

   - Pydantic validates structure and types
   - Custom validators check constraints
   - References between components are resolved

3. **Graph Construction**

   .. code-block:: python

      # Build the computational graph for an analysis
      model = ws.model("my_analysis")

   - Components are linked through a dependency graph
   - Distributions and functions are converted to PyTensor ops in dependency
     order

4. **Evaluation**

   .. code-block:: python

      # Evaluate one distribution
      result = model.logpdf("dist_name", **parameters)

      # Or compile the negative log-likelihood for a minimizer
      nll = model.compile_nll()

   - PyTensor compiles optimized computation
   - The graph is symbolic, so PyTensor can differentiate it
   - Batch evaluation supported via broadcasting (see :doc:`/explanation/broadcasting`)

:doc:`/explanation/building_a_model` explains these steps from the user's side.

Graph Construction
~~~~~~~~~~~~~~~~~~

``src/pyhs3/networks.py`` and ``GraphBuilder`` in
``src/pyhs3/model/graph.py`` build the graph:

1. Collect all components (distributions, functions, and the modifiers and
   distributions they hold as internal nodes)
2. Build a dependency graph with rustworkx (``build_dependency_graph``): the
   components and the parameters they reference.  The build sorts the graph
   topologically, so a circular reference fails here, naming the names on one
   cycle
3. Copy the graph, keeping only the nodes the likelihood needs when the model
   has one
4. Group instances of batchable types into families on that copy (see
   :doc:`explanation/batched_families`)
5. Topologically sort the copy to determine evaluation order
6. Convert each node to PyTensor ops in that order

The docstrings of these functions describe the invariants each step relies on.
The dependency graph does not depend on a parameter point, and nothing changes
it after the build: family planning rewires its own copy.  ``Workspace.model``
builds the graph once per call and shares it between the checks an analysis
must pass before its model is built (``src/pyhs3/_analysis_checks.py``) and the
``Model``.  The workspace can be edited in place, so it keeps no graph between
calls.  The ``Model`` checks only the parameter point it is built with against
the graph, and rejects an entry named like a function, distribution, modifier
or constant; another parameter point of the workspace may hold such an entry.
Building the graph compiles nothing: PyTensor compiles a function the first
time ``Model.logpdf`` evaluates a distribution, or when you call
``Model.compile_nll()``.

Expression Parsing
~~~~~~~~~~~~~~~~~~

``src/pyhs3/generic_parse.py`` turns the expression strings of generic
functions and distributions into PyTensor ops. This allows users to specify
custom mathematical expressions in HS3 JSON. The HS3 grammar is a Lark grammar,
``src/pyhs3/generic_expression.lark``, with one rule per precedence level. Lark's
LALR parser reads each expression, and a transformer builds the SymPy expression
as the parser matches each rule, so no expression is ever evaluated as Python.
The comparison and logical operators become unevaluated SymPy functions named
after their PyTensor ops, and ``sympy.lambdify`` maps every function to its op.

HistFactory Support
~~~~~~~~~~~~~~~~~~~

HistFactory is a major use case, with dedicated support in
``src/pyhs3/distributions/histfactory/``: the channel distribution, its
samples, the modifiers and their interpolation codes.

Modifier Naming in the Dependency Graph
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Modifiers themselves have simple names (e.g., ``"lumi"``), or none: HS3 v0.3 makes the ``name`` of a sample and of a modifier optional. When incorporated into the dependency graph by ``histfactory_dist`` (or the ``histfactory`` function, which shares the code in ``HistFactoryPrediction.get_internal_nodes``), each modifier is given a unique identifier from its position. HS3 v0.3 requires the names of parameters, variables, functions and distributions to be identifiers. pyhs3 checks the names of distributions and functions, and of continuous and fixed domain axes, with ``src/pyhs3/identifiers.py``, so none of them contains ``/`` or clashes with these node names. This design distinguishes individual modifier instances while allowing parameters to indicate correlation:

- **Modifier names** in JSON/specification: Simple names like ``"lumi"``, optional
- **Internal graph node names**: Positions like ``"{dist_name}/{sample_index}/{modifier_index}/{modifier_type}"``
- **Parameter names**: Indicate correlation - modifiers sharing the same parameter name are correlated

.. code-block:: python

    # Example: Two modifiers with the same name "lumi" in different channels
    {
        "name": "lumi",  # Simple modifier name
        "parameters": ["lumi"],  # Shared parameter = correlated
        "type": "normsys",
        # ...
    }

    # As the first modifier of the first sample of channel "SR", it
    # internally becomes node "SR/0/0/normsys" in the dependency graph

    {
        "name": "lumi",  # Same modifier name (different channel)
        "parameters": ["lumi"],  # Same parameter = correlated
        "type": "normsys",
        # ...
    }

    # As the first modifier of the second sample of channel "CR", it
    # internally becomes node "CR/1/0/normsys" in the dependency graph

This design allows:

- Each modifier instance to be uniquely identified in the dependency graph
- Correlations to be expressed naturally through shared parameter names
- Clear separation between modifier identity and parameter correlation structure

Error Handling
~~~~~~~~~~~~~~

pyhs3's own exception classes live in ``src/pyhs3/exceptions.py`` and derive
from ``HS3Exception``. pyhs3 also raises built-in exceptions, for example a
``ValueError`` when ``Workspace.model`` is given no target or a name the
workspace doesn't list, so catching ``HS3Exception`` alone doesn't catch every
error.

Performance Considerations
~~~~~~~~~~~~~~~~~~~~~~~~~~

- Compile time grows with the size of the PyTensor graph, so the first
  evaluation of a large model is dominated by compilation
- Evaluate many points at once through broadcasting rather than in a Python
  loop (see :doc:`/explanation/broadcasting`)
- :doc:`explanation/batched_families` and
  :doc:`explanation/duplicate_subexpressions` explain how pyhs3 keeps large
  graphs small

Further Reading
~~~~~~~~~~~~~~~

- `HS3 Specification <https://hep-statistics-serialization-standard.github.io/>`_
- `PyTensor Documentation <https://pytensor.readthedocs.io/>`_
- `Pydantic Documentation <https://docs.pydantic.dev/latest/>`_
- `Scientific Python Developer Guide <https://learn.scientific-python.org/development/>`_
- :doc:`CONTRIBUTING` - Contributor guide
- :doc:`testing` - Testing guide
- :doc:`development` - Development workflow
- :doc:`/reference/api` - API reference
- :doc:`/explanation/building_a_model` - How pyhs3 builds a model

.. diataxis: how-to
.. status: implemented

Extension Points
----------------

:doc:`defining_components` describes the methods each kind of component
implements and how to register it; these are the steps for adding one to
pyhs3 itself. Follow the conventions in :doc:`CONTRIBUTING` and the testing
requirements in :doc:`testing`.

Adding New Distributions
~~~~~~~~~~~~~~~~~~~~~~~~

1. Create class inheriting from ``Distribution`` in the themed module of
   ``src/pyhs3/distributions/`` it belongs to (``basic.py``, ``physics.py``
   and so on), or in a new module
2. Implement the ``likelihood()`` method (required). If the class keeps
   per-object state while it builds its expression, set
   ``share_identical_expressions = False``
3. Optionally override ``log_likelihood()`` with an analytic log-density, and
   ``log_prob_terms()`` for terms that enter once per channel
4. Decide how the distribution is normalized over a bounded observable: by
   default pyhs3 integrates it numerically; provide
   ``normalization_expression()`` for an exact integral, or set
   ``_normalizable = False`` for a distribution that is normalized by
   construction (see :doc:`/explanation/normalization`)
5. Add the class to its module's ``distributions`` registry. Workspaces look
   each entry's ``type`` up in ``registered_distributions`` in
   ``src/pyhs3/distributions/__init__.py``, which merges the registries of the
   modules it lists, so for a new module also merge its ``distributions``
   there
6. Export the class from ``src/pyhs3/distributions/__init__.py`` (add it to
   ``__all__``) and list it in the ``Distributions`` autosummary of
   ``docs/reference/api.rst``
7. Write unit tests in ``tests/test_distributions.py`` (see :doc:`testing`)

Example skeleton. It declares no observable, so normalization never applies
to it; the ``DecayDist`` example in :doc:`defining_components` shows a
complete distribution, written as a ``BatchableDistribution``:

.. doctest::

   >>> from __future__ import annotations
   >>> from typing import Literal, cast
   >>> import pytensor.tensor as pt
   >>> from pyhs3.distributions.core import Distribution
   >>> from pyhs3.context import Context
   >>> from pyhs3.typing.aliases import TensorVar
   >>>
   >>> class MyDistribution(Distribution):
   ...     """My custom distribution."""
   ...     type: Literal["my_dist"] = "my_dist"
   ...     param1: str | float  # Parameter name or numeric value
   ...     param2: str | float  # Parameter name or numeric value
   ...     def likelihood(self, context: Context) -> TensorVar:
   ...         """Main probability model implementation."""
   ...         # Get processed parameters from context
   ...         p1 = context[self._parameters["param1"]]
   ...         p2 = context[self._parameters["param2"]]
   ...         # Implement your PDF/PMF here
   ...         # Example: return some_probability_expression
   ...         return cast(TensorVar, pt.constant(1.0))  # Replace with actual implementation
   ...

Adding New Functions
~~~~~~~~~~~~~~~~~~~~

1. Create class inheriting from ``Function``, or from ``BatchableFunction`` if
   many instances can be evaluated together (see :doc:`defining_components`)
2. Implement the ``_expression`` method (and ``batch_expressions`` for a
   batchable type)
3. Add the class to its module's ``functions`` registry. Workspaces look each
   entry's ``type`` up in ``registered_functions`` in
   ``src/pyhs3/functions/__init__.py``, which merges only the modules it
   imports, so for a new module also import it there and merge its
   ``functions`` into ``registered_functions``
4. Export the class from ``src/pyhs3/functions/__init__.py`` and list it in
   the ``Functions`` autosummary of ``docs/reference/api.rst``
5. Write unit tests in ``tests/test_functions.py`` (see :doc:`testing`)
