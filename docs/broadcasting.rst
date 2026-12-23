Broadcasting with Vector Parameters
====================================

PyHS3 supports broadcasting operations by allowing parameters to be vectors instead of scalars. This is useful when you want to evaluate the same model at multiple parameter points simultaneously.

Basic Usage
-----------

By default, most parameters are scalar tensors. However, parameters identified as observables (via likelihood data axes) are automatically created as 1D vectors to enable batched evaluation and numerical integration:

.. doctest::

    >>> import pyhs3
    >>> import pytensor.tensor as pt
    >>> import numpy as np
    >>> # Create workspace with a simple Gaussian
    >>> workspace_data = {
    ...     "metadata": {"hs3_version": "0.3"},
    ...     "distributions": [
    ...         {
    ...             "mean": "mu",
    ...             "name": "model",
    ...             "sigma": "sigma",
    ...             "type": "gaussian_dist",
    ...             "x": "x",
    ...         }
    ...     ],
    ...     "parameter_points": [
    ...         {
    ...             "name": "default_values",
    ...             "parameters": [
    ...                 {"name": "x", "value": 0.0},
    ...                 {"name": "mu", "value": 0.0},
    ...                 {"name": "sigma", "value": 1.0},
    ...             ],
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
    >>> ws = pyhs3.Workspace(**workspace_data)
    >>> model = ws.model(domain="default_domain", parameter_set="default_values")
    <BLANKLINE>
    >>> # Scalar evaluation
    >>> parameters = {"x": 0.0, "mu": 0.0, "sigma": 1.0}
    >>> result = model.logpdf_unsafe("model", **parameters)
    >>> print(f"Scalar result: {result}")
    Scalar result: -0.9189385332046727

Converting Parameters to Vectors
--------------------------------

To enable broadcasting, set the parameter's ``kind`` in a parameter point of the workspace before creating the model:

.. doctest::

    :options: +ELLIPSIS

    >>> import warnings
    >>> # Add a parameter point whose 'x' is a vector
    >>> vector_point = {
    ...     "name": "vector_x",
    ...     "parameters": [
    ...         {"name": "x", "value": 0.0, "kind": pt.vector},
    ...         {"name": "mu", "value": 0.0},
    ...         {"name": "sigma", "value": 1.0},
    ...     ],
    ... }
    >>> ws = pyhs3.Workspace(
    ...     **dict(
    ...         workspace_data,
    ...         parameter_points=[*workspace_data["parameter_points"], vector_point],
    ...     )
    ... )
    >>> with warnings.catch_warnings(record=True) as w:
    ...     warnings.simplefilter("always")
    ...     # Create new model with vector parameter
    ...     new_model = ws.model(domain="default_domain", parameter_set="vector_x")
    ...     print(w[0].message)  # shows the warning in the docs
    ...
    <BLANKLINE>
    Parameter 'x' has kind override vector (default would be scalar)

Now you can pass vector values for the ``x`` parameter:

.. code-block:: pycon

    >>> # Vector evaluation - multiple x values at once
    >>> parameters = {"x": [0.0, 1.0, 2.0], "mu": 0.0, "sigma": 1.0}
    >>> results = new_model.logpdf_unsafe("model", **parameters)
    >>> print(f"Vector results: {results}")
    Vector results: [[-0.91893853 -1.41893853 -2.91893853]]

Understanding the Model Structure
---------------------------------

You can inspect the model to understand its parameter structure:

.. code-block:: pycon

    >>> print(model)  # doctest: +ELLIPSIS
    Model(
        mode: CVM
        parameters: 3 (...)
        distributions: 1 (model)
        functions: 0 ()
    )
    >>> # Check parameter types
    >>> print(f"Parameters: {sorted(model.parameters)}")
    Parameters: ['mu', 'sigma', 'x']
    >>> print(f"x parameter type: {type(model.parameters['x'])}")
    x parameter type: <class 'pytensor.tensor.variable.TensorVariable'>
    >>> # Check parameter set configuration
    >>> print(f"Parameter set: {model.context.parameter_set}")  # doctest: +ELLIPSIS
    Parameter set: ...
    >>> print(f"x parameter config: {model.context.parameter_set['x']}")
    x parameter config: name='x'

Behavior Difference: Scalar vs Vector Parameters
------------------------------------------------

In the scalar ``model``, every parameter is a 0-dimensional input. Below,
``x`` has shape ``(3,)`` while ``mu`` and ``sigma`` each have shape ``()``.
The scalar model does not broadcast over ``x``: its compiled function takes
exactly one value of ``x``. For this dimensionality mismatch,
:meth:`~pyhs3.Model.pdf` and :meth:`~pyhs3.Model.logpdf` raise a
``ValueError`` naming the parameter:

.. doctest::

    >>> import numpy as np
    >>> result = model.pdf(
    ...     "model", x=np.array([0.0, 1.0, 2.0]), mu=np.array(0.0), sigma=np.array(1.0)
    ... )
    Traceback (most recent call last):
    ...
    ValueError: Parameter 'x' of 'model' expects a 0-dimensional array, got shape (3,).

:meth:`~pyhs3.Model.pdf_unsafe` and :meth:`~pyhs3.Model.logpdf_unsafe` skip
this check, so the same call through them returns the density at the first
element only:

.. doctest::

    >>> parameters = {"x": [0.0, 1.0, 2.0], "mu": 0.0, "sigma": 1.0}
    >>> print(f"{model.pdf_unsafe('model', **parameters):.8f}")
    0.39894228

    >>> # Compare with vector model - shape (1, N): override vectors sit on axis 1
    >>> result_vector = new_model.pdf_unsafe("model", **parameters)
    >>> print(f"Result with vector model: {result_vector}")
    Result with vector model: [[0.39894228 0.24197072 0.05399097]]

Complete Example
----------------

Here's a complete working example:

.. doctest::

    :options: +ELLIPSIS

    >>> import pyhs3
    >>> import pytensor.tensor as pt
    >>> import numpy as np
    >>> import warnings
    >>> # Define workspace
    >>> workspace_data = {
    ...     "metadata": {"hs3_version": "0.3"},
    ...     "distributions": [
    ...         {
    ...             "mean": "mu",
    ...             "name": "gaussian",
    ...             "sigma": "sigma",
    ...             "type": "gaussian_dist",
    ...             "x": "x",
    ...         }
    ...     ],
    ...     "parameter_points": [
    ...         {
    ...             "name": "default_values",
    ...             "parameters": [
    ...                 {"name": "x", "value": 0.0},
    ...                 {"name": "mu", "value": 0.0},
    ...                 {"name": "sigma", "value": 1.0},
    ...             ],
    ...         },
    ...         {
    ...             "name": "vector_x",
    ...             "parameters": [
    ...                 {"name": "x", "value": 0.0, "kind": pt.vector},
    ...                 {"name": "mu", "value": 0.0},
    ...                 {"name": "sigma", "value": 1.0},
    ...             ],
    ...         },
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
    >>> ws = pyhs3.Workspace(**workspace_data)
    >>> # Method 1: Scalar evaluation
    >>> scalar_model = ws.model(domain="default_domain", parameter_set="default_values")
    <BLANKLINE>
    >>> scalar_result = scalar_model.logpdf_unsafe("gaussian", x=0.0, mu=0.0, sigma=1.0)
    >>> print(f"Scalar: {scalar_result}")
    Scalar: -0.9189385332046727
    >>> # Method 2: Vector evaluation
    >>> with warnings.catch_warnings(record=True) as w:
    ...     warnings.simplefilter("always")
    ...     vector_model = ws.model(domain="default_domain", parameter_set="vector_x")
    ...     print(w[0].message)  # shows the warning in the docs
    ...
    <BLANKLINE>
    Parameter 'x' has kind override vector (default would be scalar)
    >>> # Evaluate at multiple x values
    >>> x_values = np.linspace(-2, 2, 5)
    >>> vector_results = vector_model.logpdf_unsafe(
    ...     "gaussian", x=x_values.tolist(), mu=0.0, sigma=1.0
    ... )
    >>> print(f"Vector: {vector_results}")
    Vector: [[-2.91893853 -1.41893853 -0.91893853 -1.41893853 -2.91893853]]

Axis Convention
---------------

PyHS3 assigns each vector parameter a fixed axis so that broadcasting is
unambiguous:

- **Observables** (``pt.vector``, axis 0): shape ``(N, 1)`` — the event
  dimension sits on the first axis.  Summing ``log_pdf`` over ``axis=0``
  yields the per-parameter-point log-probability.
- **Override vectors** (``pt.vector`` via ``kind`` override, axis 1): shape
  ``(1, M)`` — the scan dimension sits on the second axis.  Combined with an
  observable ``(N, 1)``, the pdf evaluates as ``(N, M)`` and summing over
  ``axis=0`` yields an ``(M,)`` NLL for each of the ``M`` parameter points.
- **Scalars** (``pt.scalar``): no reshape, broadcast trivially.
- **Constants** (``pt.constant``): baked at graph construction time, invisible
  to ``explicit_graph_inputs`` and JAX transpilation.

As a consequence, ``model.log_prob`` has shape ``(M,)`` when parameters are
batched over ``M`` points, and is a 0-d scalar when every free parameter is a
scalar.

Current Behavior
----------------

- Parameters identified as observables (via likelihood data axes) are automatically
  created as 1D vectors (``pt.vector``) placed on axis 0.  This enables batched
  evaluation and numerical integration over the observable domain.
- Non-observable parameters default to scalars (``pt.scalar``).
- Users can override the default ``kind`` on a ``ParameterPoint`` before model
  creation to enable parameter-scan broadcasting (axis 1).  A warning is emitted
  when the override differs from the automatically determined default.
- The ``kind`` must be set before creating the model.

See Also
--------

- :doc:`/howto/evaluate_model` - Evaluating a model's pdf/logpdf, including
  the ``kind`` override pattern shown above
- :doc:`/explanation/building_a_model` - Why observables are auto-vectorized
  and how parameter discovery works
