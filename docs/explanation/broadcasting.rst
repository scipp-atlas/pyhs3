.. diataxis: explanation
.. status: implemented

Vector Parameters and Broadcasting
==================================

A compiled pyhs3 model evaluates many points in one call when some of its
inputs are vectors. This page explains which parameters the model creates as
vectors, which axis each kind of vector occupies, and the shapes the results
take as a consequence. For the steps to make a parameter a vector, see
:doc:`/howto/evaluate_model`.

Which parameters are vectors
----------------------------

When a model builds a free parameter, it chooses the tensor type from the
parameter's role:

- An **observable** is a vector (``pt.vector``) holding one value per point
  at which the density is evaluated, such as one per event of unbinned data.
  A parameter is an observable when it names an axis of the data that a
  likelihood pairs with its distributions, or when its name ends in
  ``_observed``.
- Every other free parameter is a scalar (``pt.scalar``).
- A parameter with ``const=True`` in its parameter point, or on a fixed axis
  of the domain, is not an input: the model bakes its value into the graph as
  a constant.

A ``kind`` in a parameter point replaces the default for that parameter. The
model reads it while it builds the graph, so set it in the workspace before
you call :meth:`~pyhs3.Workspace.model`. When the override differs from the
default, the model warns, naming the parameter, the override and the default.

Which axis each vector occupies
-------------------------------

``model.parameters`` holds a 1-D tensor for every vector parameter, and
that is the input you pass values to. Inside the graph, the distributions
see a 2-D view of it instead, and the two kinds of vector sit on different
axes:

- An observable with ``N`` values has shape ``(N, 1)``: events run along
  axis 0.
- A vector from a ``kind`` override with ``M`` values has shape ``(1, M)``:
  parameter points run along axis 1.
- A scalar has no axes and broadcasts against either.

Because the two kinds of vector occupy different axes, they do not pair up
element by element. An observable with ``N`` values and a parameter with
``M`` values broadcast to ``(N, M)``: the density of every event at every
parameter point. :attr:`~pyhs3.Model.log_prob` sums the per-event terms over
axis 0, so it has shape ``(M,)``, one joint log-probability per parameter
point, and shape ``()`` when every free parameter is a scalar.

The workspace below pairs a Gaussian with four unbinned events of ``x``, so
``x`` is an observable, and overrides ``mu`` to a vector to scan it:

.. doctest:: broadcasting

    >>> import warnings
    >>> import numpy as np
    >>> import pytensor
    >>> import pytensor.tensor as pt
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
    ...     "parameter_points": [
    ...         {
    ...             "name": "nominal",
    ...             "parameters": [
    ...                 {"name": "mu", "value": 0.0},
    ...                 {"name": "sigma", "value": 1.0},
    ...             ],
    ...         },
    ...         {
    ...             "name": "scan",
    ...             "parameters": [
    ...                 {"name": "mu", "value": 0.0, "kind": pt.vector},
    ...                 {"name": "sigma", "value": 1.0},
    ...             ],
    ...         },
    ...     ],
    ...     "domains": [
    ...         {
    ...             "name": "fit_region",
    ...             "type": "product_domain",
    ...             "axes": [
    ...                 {"name": "mu", "min": -5.0, "max": 5.0},
    ...                 {"name": "sigma", "min": 0.01, "max": 10.0},
    ...             ],
    ...         }
    ...     ],
    ...     "data": [
    ...         {
    ...             "name": "observed_x",
    ...             "type": "unbinned",
    ...             "entries": [[0.4], [-0.2], [0.1], [1.0]],
    ...             "axes": [{"name": "x", "min": -5.0, "max": 5.0}],
    ...         }
    ...     ],
    ...     "likelihoods": [{"name": "L", "distributions": ["gauss"], "data": ["observed_x"]}],
    ... }
    >>> ws = pyhs3.Workspace(**workspace_json)
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     scan_model = ws.model(likelihood="L", parameter_set="scan", progress=False)
    ...
    >>> print(caught[0].message)
    Parameter 'mu' has kind override vector (default would be scalar)
    >>> x = np.array([0.4, -0.2, 0.1, 1.0])  # N = 4 events
    >>> mu = np.array([-1.0, 0.0, 1.0])  # M = 3 parameter points
    >>> scan_model.pdf("gauss", x=x, mu=mu, sigma=np.array(1.0)).shape
    (4, 3)
    >>> inputs = [scan_model.parameters[name] for name in ("x", "mu", "sigma")]
    >>> log_prob = pytensor.function(inputs, scan_model.log_prob)
    >>> log_prob(x, mu, 1.0).shape
    (3,)

Without an observable in the model, a vector from a ``kind`` override still
sits on axis 1, so :meth:`~pyhs3.Model.pdf` returns shape ``(1, M)``, as in
:doc:`/howto/evaluate_model`.

What a scalar parameter does with several values
------------------------------------------------

A scalar parameter compiles to an input that takes exactly one value, and
the compiled function does not broadcast over it. :meth:`~pyhs3.Model.pdf`
and :meth:`~pyhs3.Model.logpdf` check the dimensions of every value you pass
and raise a ``ValueError`` naming the parameter:

.. doctest:: broadcasting

    >>> model = ws.model(likelihood="L", parameter_set="nominal", progress=False)
    >>> model.pdf("gauss", x=x, mu=mu, sigma=np.array(1.0))
    Traceback (most recent call last):
    ...
    ValueError: Parameter 'mu' of 'gauss' expects a 0-dimensional array, got shape (3,).

.. warning::

    :meth:`~pyhs3.Model.pdf_unsafe` and :meth:`~pyhs3.Model.logpdf_unsafe`
    skip this check. Given several values for a scalar parameter, they use
    the first one and return no error, so the result silently covers one
    parameter point instead of ``M``:

    .. doctest:: broadcasting

        >>> model.pdf_unsafe("gauss", x=x, mu=mu, sigma=1.0).shape
        (4, 1)
        >>> bool(
        ...     np.allclose(
        ...         model.pdf_unsafe("gauss", x=x, mu=mu, sigma=1.0),
        ...         model.pdf_unsafe("gauss", x=x, mu=mu[0], sigma=1.0),
        ...     )
        ... )
        True
