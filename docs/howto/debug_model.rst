.. diataxis: how-to
.. status: implemented

Debug a Model
==============

A model isn't evaluating the way you expect — a parameter is missing, a
distribution isn't there, or you need to see what pyhs3 actually compiled.

.. doctest:: debug-model

    >>> import pyhs3
    >>> workspace_json = {
    ...     "metadata": {"hs3_version": "0.3"},
    ...     "distributions": [
    ...         {
    ...             "name": "gauss",
    ...             "type": "gaussian_dist",
    ...             "x": "x",
    ...             "mean": "mu",
    ...             "sigma": "sigma",
    ...         }
    ...     ],
    ...     "domains": [
    ...         {
    ...             "name": "default_domain",
    ...             "type": "product_domain",
    ...             "axes": [
    ...                 {"name": "x", "min": -5.0, "max": 5.0},
    ...                 {"name": "mu", "min": -2.0, "max": 2.0},
    ...                 {"name": "sigma", "min": 0.1, "max": 3.0},
    ...             ],
    ...         }
    ...     ],
    ... }
    >>> ws = pyhs3.Workspace(**workspace_json)
    >>> model = ws.model(domain="default_domain", progress=False)

Check what the model discovered
-----------------------------------

Print the model for a one-line overview of its mode and component counts:

.. doctest::

    >>> print(model)  # doctest: +ELLIPSIS
    Model(
        mode: ...
        parameters: ... (...)
        distributions: ... (...)
        functions: ... (...)
    )

List the exact parameters, distributions, and functions pyhs3 discovered by
name:

.. doctest::

    >>> sorted(model.parameters)
    ['mu', 'sigma', 'x']
    >>> sorted(model.distributions)
    ['gauss']
    >>> sorted(model.functions)
    []

If a parameter you expected is missing, it was never referenced by any
distribution or function in the workspace — pyhs3 only discovers parameters
that something actually depends on.

To check what kind of entity a name refers to, call ``entity_type()``. It
returns ``"distribution"``, ``"function"``, ``"parameter"`` or
``"constant"``, and raises ``ValueError`` for a name the model does not
contain, such as the name of a HistFactory modifier:

.. doctest::

    >>> model.entity_type("gauss")
    'distribution'
    >>> model.entity_type("mu")
    'parameter'

Inspect a distribution's computation graph
-----------------------------------------------

``graph_summary()`` reports how many inputs and operations went into
building one distribution, and whether it has been compiled yet:

.. doctest::

    >>> print(model.graph_summary("gauss"))  # doctest: +ELLIPSIS
    Distribution 'gauss':
        Input variables: ...
        Graph operations: ...
        Operation types: ...
        Mode: ...
        Compiled: ...

"Compiled: No" reflects only the ``pdf``/``pdf_unsafe`` path: it flips to
"Yes" the first time you call one of those two for this distribution.
``logpdf``/``logpdf_unsafe`` compile and cache a separate log-space
function on their own first call, which this summary doesn't report — see
:doc:`/explanation/building_a_model`.

Visualize the graph
-----------------------

``visualize_graph()`` renders the computation graph to an image file, using
the optional ``pydot`` dependency:

.. doctest::

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmpdir:
    ...     path = model.visualize_graph("gauss", fmt="svg", path=tmpdir)
    ...     print(path.endswith("gauss_graph.svg"))
    ...
    True

If ``pydot`` isn't installed, ``visualize_graph()`` raises ``ImportError``
with an install hint rather than failing with an unrelated traceback deeper
in PyTensor.

Recreate a model in a slower, more explicit compilation mode
------------------------------------------------------------------

The default compilation mode (``"CVM"``) optimizes for evaluation
speed at the cost of compile time and debuggability. Two stricter modes help
when you suspect a numerical or graph-construction bug rather than a
modeling mistake:

- ``mode="DebugMode"`` re-checks PyTensor's own optimizations against a
  reference implementation on every call, catching a rewrite that changes
  the result it shouldn't.
- ``mode="NanGuardMode"`` checks every intermediate value for ``NaN``,
  ``Inf``, and unusually large values as the graph executes, pinpointing the
  operation that first produced one rather than letting it propagate
  silently into the final result.

.. code-block:: python

    debug_model = ws.model(domain="default_domain", mode="DebugMode")
    nanguard_model = ws.model(domain="default_domain", mode="NanGuardMode")

See :class:`~pyhs3.Model` for every ``mode`` value pyhs3 accepts (documented
in its constructor docstring).
