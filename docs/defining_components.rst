Defining Custom Functions and Distributions
============================================

pyhs3 builds every function and distribution of a workspace from a Python
class. To support a ``type`` that pyhs3 does not ship, you write a subclass
of :class:`~pyhs3.functions.Function` or
:class:`~pyhs3.distributions.Distribution` and register it. Custom components
follow the :external+hs3:ref:`HS3 specification <hs3.sec:distributions>` for
distributions and :external+hs3:ref:`functions <hs3.sec:functions>`.

.. diataxis: how-to
.. status: implemented

Write a distribution
--------------------

Subclass :class:`~pyhs3.distributions.Distribution`, give it a ``type``
literal and one field per input, and implement ``likelihood()``, the density
up to a constant factor:

.. doctest:: components

    >>> from typing import Literal
    >>> import numpy as np
    >>> import pytensor.tensor as pt
    >>> from pyhs3 import Model
    >>> from pyhs3.distributions import Distribution, Distributions
    >>> from pyhs3.functions import Functions
    >>> from pyhs3.parameter_context import ParameterContext
    >>> from pyhs3.parameter_points import ParameterPoint, ParameterSet
    >>> class CustomGaussianDist(Distribution):
    ...     """Gaussian density, up to its normalization."""
    ...     type: Literal["custom_gaussian"] = "custom_gaussian"
    ...     x: str
    ...     mean: str | float  # a parameter name or a number
    ...     sigma: str | float
    ...     def likelihood(self, context):
    ...         x = context[self._parameters["x"]]
    ...         mean = context[self._parameters["mean"]]
    ...         sigma = context[self._parameters["sigma"]]
    ...         return pt.exp(-0.5 * ((x - mean) / sigma) ** 2)
    ...

The base class turns each field into the name of a tensor in the model's
context, and ``self._parameters[field]`` holds that name. A string names a
parameter, function or distribution; a number becomes a constant that the
class creates for you, named ``constant_<name>_<field>``:

.. doctest:: components

    >>> signal = CustomGaussianDist(name="signal", x="x", mean="mu", sigma=0.5)
    >>> signal._parameters["sigma"]
    'constant_signal_sigma'
    >>> sorted(signal.parameters)
    ['constant_signal_sigma', 'mu', 'x']

:class:`~pyhs3.base.Evaluable` lists the field types this applies to. A
``bool`` field, a field left at ``None``, and a field you mark with
``json_schema_extra={"preprocess": False}`` are not treated as inputs.

A model normalizes the density over each observable it depends on (see
:doc:`/explanation/normalization`), so ``likelihood()`` can leave out
constant factors. Here ``x`` is an observable on :math:`[-5, 5]`, so the
model evaluates all events in one call and returns shape ``(N, 1)``:

.. doctest:: components

    >>> model = Model(
    ...     context=ParameterContext(
    ...         parameter_set=ParameterSet(
    ...             name="default", parameters=[ParameterPoint(name="mu", value=0.0)]
    ...         ),
    ...     ),
    ...     distributions=Distributions([signal]),
    ...     functions=Functions([]),
    ...     observables={"x": (-5.0, 5.0)},
    ...     progress=False,
    ... )
    >>> density = model.pdf("signal", x=np.array([0.0, 0.5]), mu=np.array(0.0))
    >>> density.shape
    (2, 1)
    >>> np.round(density.ravel(), 4)
    array([0.7979, 0.4839])

Where a closed form of the log-density exists, also override
``log_likelihood()``. The default takes the log of ``likelihood()``, which
underflows to ``-inf`` far from the mode where the log-density is finite.

Do not override ``expression()`` or ``log_expression()``: they apply the
normalization to ``likelihood()`` and ``log_likelihood()``.

.. diataxis: how-to
.. status: implemented

Write a function
----------------

Subclass :class:`~pyhs3.functions.Function` and implement ``_expression()``.
The public ``expression()`` calls it and names the result. A list field of
names and numbers becomes one input per entry, and
``get_parameter_list(context, field)`` returns their tensors in the original
order. A field that configures the function rather than naming an input
needs ``json_schema_extra={"preprocess": False}``, and you can check it with
a Pydantic validator:

.. doctest:: components

    >>> from pydantic import Field, model_validator
    >>> from pyhs3.functions import Function
    >>> class WeightedProductFunction(Function):
    ...     """Product of factors, each raised to its weight."""
    ...     type: Literal["weighted_product"] = "weighted_product"
    ...     factors: list[str | float]
    ...     weights: list[float] = Field(json_schema_extra={"preprocess": False})
    ...     @model_validator(mode="after")
    ...     def check_lengths(self):
    ...         if len(self.factors) != len(self.weights):
    ...             raise ValueError("factors and weights must have the same length")
    ...         return self
    ...     def _expression(self, context):
    ...         result = pt.constant(1.0)
    ...         factors = self.get_parameter_list(context, "factors")
    ...         for factor, weight in zip(factors, self.weights, strict=True):
    ...             result = result * factor**weight
    ...         return result
    ...
    >>> norm = WeightedProductFunction(name="norm", factors=["a", 2.0], weights=[2.0, 0.5])
    >>> sorted(norm.parameters)
    ['a', 'constant_norm_factors[1]']

If your function is a density that can stand in for a distribution, for
example as a summand of a ``mixture_dist``, and its log has a closed form,
also override
:meth:`~pyhs3.functions.Function.log_density_expression`. Composite
distributions read that log instead of the log of ``expression()``, which
underflows to ``-inf`` far from the mode.

.. diataxis: how-to
.. status: implemented

Register a component
--------------------

Add your class to the registry, keyed by the value of the class's ``type``
field: ``pyhs3.functions.registered_functions`` for functions,
``pyhs3.distributions.registered_distributions`` for distributions. A
workspace that names that ``type`` then loads your class:

.. doctest:: registration

    >>> from typing import Literal
    >>> import pyhs3
    >>> from pyhs3.functions import Function, registered_functions
    >>> class DoubledFunction(Function):
    ...     type: Literal["doubled"] = "doubled"
    ...     x: str
    ...     def _expression(self, context):
    ...         return 2.0 * context[self.x]
    ...
    >>> registered_functions["doubled"] = DoubledFunction
    >>> ws = pyhs3.Workspace(
    ...     metadata={"hs3_version": "0.3"},
    ...     functions=[{"name": "twice_mu", "type": "doubled", "x": "mu"}],
    ... )
    >>> type(ws.functions["twice_mu"]).__name__
    'DoubledFunction'

A workspace looks each entry's ``type`` up in these registries when it
validates, so register your classes before you load a workspace that uses
them. An unregistered ``type`` fails validation with a message that lists the
registered types. Instances you construct in Python skip the lookup, so
``Distributions([CustomGaussianDist(...)])`` works without registering, as in
`Write a distribution`_.

.. diataxis: how-to
.. status: implemented

Provide an analytic normalization
---------------------------------

Without further code, the model normalizes your distribution numerically
(see :doc:`/explanation/normalization`). To normalize it exactly, override
``normalization_expression(context, observable_name)`` to return an
antiderivative :math:`F(x)` of ``likelihood()``; the model evaluates
:math:`F(x_{\max}) - F(x_{\min})` itself. Return ``None`` for an observable
you have no antiderivative for, and the model integrates numerically
instead. For a density :math:`f(x) = x`:

.. doctest:: components

    >>> from pytensor.compile.maker import function
    >>> from pyhs3.context import Context
    >>> class LinearDist(Distribution):
    ...     """Density proportional to x."""
    ...     type: Literal["linear_dist"] = "linear_dist"
    ...     x: str
    ...     def likelihood(self, context):
    ...         return context[self._parameters["x"]]
    ...     def normalization_expression(self, context, observable_name):
    ...         if observable_name != self._parameters["x"]:
    ...             return None
    ...         return context[observable_name] ** 2 / 2.0  # F(x) = x^2 / 2
    ...
    >>> linear = LinearDist(name="linear", x="x")
    >>> x_var = pt.vector("x")
    >>> context = Context(parameters={"x": x_var}, observables={"x": (0.0, 10.0)})
    >>> f = function([x_var], linear.expression(context))
    >>> xs = np.linspace(0.0, 10.0, 10000)  # shape (10000,)
    >>> bool(abs(np.trapezoid(f(xs), xs) - 1.0) < 1e-10)
    True

The antiderivative must hold with the distribution's other inputs fixed. If
one of them is computed from the observable, return ``None`` so the model
falls back to numerical integration.

If your density has kinks but no antiderivative, override
``breakpoints(context, observable_name)`` to return their positions in the
coordinate of the integrated observable. The model clips scalar points to the
observable domain and integrates each smooth piece with 96-point
Gauss-Legendre quadrature; non-scalar points fall back to the unsplit
64-point rule with a warning (vector scans are tracked in `#497 <https://github.com/scipp-atlas/pyhs3/issues/497>`_). Return an
empty list when ``observable_name`` is not the distribution's own ``x``, or
when a breakpoint is computed from the observable.

.. diataxis: how-to
.. status: implemented

Batch many instances of a component
-----------------------------------

A workspace can hold hundreds of instances of one function or distribution
type, such as one :class:`~pyhs3.functions.InterpolationFunction` per sample
and systematic, or several crystal-ball signal shapes per channel. A type that
inherits :class:`~pyhs3.functions.BatchableFunction` or
:class:`~pyhs3.distributions.BatchableDistribution` lets the model build all
instances that feed one likelihood channel with a single vectorised
expression, which pyhs3 calls a *family*, so that compile time does not grow
with their number. :doc:`explanation/batched_families` explains the design.

The model finds batchable types by inheritance, wherever their instances
appear among a model's functions or distributions, and needs no other
registration. It groups the instances of each class that feed one root
distribution into one family; a group needs at least two members, and an
instance that depends on another member of its group is built on its own. To
see which instances were built on their own instead of in a family, and why,
enable debug logging for pyhs3:

.. code-block:: python

    import logging

    logging.basicConfig()
    logging.getLogger("pyhs3").setLevel(logging.DEBUG)

Functions
~~~~~~~~~

Besides ``_expression``, a batchable type implements the classmethod
:meth:`~pyhs3.functions.BatchableFunction.batch_expressions`. It receives:

- ``members``: the instances of exactly this class in one family, in a fixed
  order;
- ``context``: a built tensor for every name the members' parameter fields
  reference;
- ``functions``: the model's function definitions (``Function`` objects, not
  tensors) by name, for a member whose inputs are themselves functions and
  whose structure you want to inspect.

It returns a dict with one entry per member name, each an expression with the
same shape as that member's own ``expression(context)``. Here each member is
a scalar:

.. doctest:: batchable

    >>> from typing import Literal
    >>> import numpy as np
    >>> import pytensor
    >>> import pytensor.tensor as pt
    >>> from pyhs3.functions import BatchableFunction
    >>> class ScaledFunction(BatchableFunction):
    ...     type: Literal["scaled"] = "scaled"
    ...     x: str
    ...     factor: float
    ...     def _expression(self, context):
    ...         return context[self.x] * self.factor
    ...     @classmethod
    ...     def batch_expressions(cls, members, context, functions):
    ...         # Stack the inputs into one (F,) vector, scale by a constant (F,)
    ...         # table, and split back into one scalar per member.
    ...         x = pt.stack([context[m.x] for m in members])
    ...         scaled = x * np.array([m.factor for m in members])
    ...         pieces = pt.split(scaled, [1] * len(members), n_splits=len(members))
    ...         return {m.name: p.reshape(()) for m, p in zip(members, pieces)}
    ...
    >>> members = [
    ...     ScaledFunction(name="a", x="u", factor=2.0),
    ...     ScaledFunction(name="b", x="v", factor=3.0),
    ... ]
    >>> u, v = pt.dscalar("u"), pt.dscalar("v")
    >>> context = {"u": u, "v": v}
    >>> outputs = ScaledFunction.batch_expressions(members, context, {})
    >>> f = pytensor.function([u, v], [outputs["a"], outputs["b"]], mode="FAST_COMPILE")
    >>> [float(y) for y in f(1.5, 4.0)]
    [3.0, 12.0]

Nothing checks at run time that the batched outputs equal each member's own
expression, so compare them yourself, as here and in your tests:

.. doctest:: batchable

    >>> g = pytensor.function(
    ...     [u, v], [m.expression(context) for m in members], mode="FAST_COMPILE"
    ... )
    >>> [float(y) for y in g(1.5, 4.0)]
    [3.0, 12.0]

The contract and the graph rules that keep a family fast:

- **Equal results:** each returned expression has the value of the member's
  own ``expression(context)``. For a member you cannot batch (for example one
  with a non-scalar input), return its own ``expression(context)`` and log the
  reason at debug level.
- **Every member:** return an entry for every member; the model raises a
  ``RuntimeError`` naming any member that is missing.
- **Fixed graph size:** build a fixed number of operations however many members
  there are. Build per-member constant tables as one numpy array from Python
  values, rather than stacking many scalar constant tensors.
- **One Split for the outputs:** read the per-member outputs with a single
  ``pt.split``, not by indexing ``result[i]`` per member; see
  :doc:`explanation/batched_families` for why.

Distributions
~~~~~~~~~~~~~

A distribution type whose math is elementwise in every parameter needs no
batching code of its own: inheriting
:class:`~pyhs3.distributions.BatchableDistribution` is a promise that
``likelihood``, ``log_likelihood`` and ``normalization_expression`` (if
defined) still compute the right values when each parameter is replaced by a
tensor of several members' values, broadcast against the observable. The
inherited :meth:`~pyhs3.distributions.BatchableDistribution.batch_log_expressions`
then evaluates the class's own ``log_expression`` once for the whole family,
normalization included, and splits the result back into one log density per
member, of shape ``(N, 1)`` for an observable with ``N`` events.

Formulas built from elementwise PyTensor operations (``+``, ``*``, ``pt.exp``,
``pt.switch``, and so on) keep that promise. A formula that reduces over an
axis, indexes or reshapes its inputs, or depends on Python-level control flow
on parameter values does not, and its type should not inherit
``BatchableDistribution``. Members are batched together when their fields name
the same non-scalar inputs, such as one observable, and differ only in scalar
parameters; a member that matches no other is built on its own, logged at debug
level. A member whose inputs are all scalars, such as a constraint on a
parameter, is never batched: it keeps its own scalar expression. Because a
member is one row of its batch, :meth:`~pyhs3.Model.pdf` of that member takes
the inputs of every member batched with it.

The built-in distributions whose math is elementwise, such as the Gaussian
and crystal-ball shapes, inherit ``BatchableDistribution`` too, so the model
batches their per-event densities by default; a type of your own opts in the
same way. :doc:`explanation/batched_families` lists the built-in types and
gives the reasons for the default. Batching makes the cold compile of the C
backend slower. To build every distribution on its own instead, pass
``batch_distributions=False`` when you build the model:

.. code-block:: python

    model = ws.model("analysis_name", batch_distributions=False)

:class:`~pyhs3.Model` takes the same argument. Functions are batched either
way.

For example, an exponential decay with an analytic normalization:

.. doctest:: batchable

    >>> from pyhs3.context import Context
    >>> from pyhs3.distributions import BatchableDistribution
    >>> class DecayDist(BatchableDistribution):
    ...     type: Literal["decay"] = "decay"
    ...     x: str
    ...     rate: str
    ...     def likelihood(self, context):
    ...         return pt.exp(-context[self.rate] * context[self.x])
    ...     def log_likelihood(self, context):
    ...         return -context[self.rate] * context[self.x]
    ...     def normalization_expression(self, context, observable_name):
    ...         rate = context[self.rate]
    ...         return -pt.exp(-rate * context[observable_name]) / rate
    ...
    >>> x = pt.dvector("x")
    >>> rates = {"r0": pt.dscalar("r0"), "r1": pt.dscalar("r1")}
    >>> context = Context(
    ...     parameters={"x": x, **rates},
    ...     observables={"x": (pt.constant(0.0), pt.constant(10.0))},
    ...     views={"x": x[:, None]},  # observables enter as (N, 1) views
    ... )
    >>> decays = [DecayDist(name=f"d{k}", x="x", rate=f"r{k}") for k in range(2)]
    >>> batched = DecayDist.batch_log_expressions(decays, context)
    >>> f = pytensor.function(
    ...     [x, *rates.values()],
    ...     [batched["d0"], batched["d1"], *(d.log_expression(context) for d in decays)],
    ...     mode="FAST_COMPILE",
    ... )
    >>> b0, b1, own0, own1 = f(np.array([0.5, 2.0, 4.0]), 0.3, 1.2)
    >>> b0.shape
    (3, 1)
    >>> bool(np.allclose(b0, own0) and np.allclose(b1, own1))
    True

As for functions, compare the batched log densities with each member's own
``log_expression`` in your tests, as above: nothing checks the elementwise
promise at run time.

.. diataxis: how-to
.. status: implemented

Fix a component that does not build
-----------------------------------

A field whose type the base class cannot turn into an input raises a
``RuntimeError`` when you create an instance. The message names the field and
where it is declared. Mark the field with
``json_schema_extra={"preprocess": False}`` if it is not an input, or change
its type:

.. doctest:: components

    >>> class OptionsDist(Distribution):
    ...     type: Literal["options"] = "options"
    ...     x: str
    ...     options: dict
    ...     def likelihood(self, context):
    ...         return context[self._parameters["x"]]
    ...
    >>> OptionsDist(name="d", x="x", options={})  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    RuntimeError: Unable to handle `options` with type `builtins.dict` on OptionsDist...

A class that leaves ``likelihood()`` (distributions) or ``_expression()``
(functions) unimplemented cannot be instantiated:

.. doctest:: components

    >>> class IncompleteDist(Distribution):
    ...     type: Literal["incomplete"] = "incomplete"
    ...     x: str
    ...
    >>> IncompleteDist(name="d", x="x")  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    TypeError: Can't instantiate abstract class IncompleteDist...

A ``KeyError`` while the model builds your component means it looked up a
name the context does not hold. Look inputs up through
``self._parameters[field]`` or ``self.get_parameter_list(context, field)``,
which hold the names of the tensors the model creates, including the
generated constants, rather than through a literal string. To see those
names for an instance, read ``parameters`` and ``constants``:

.. doctest:: components

    >>> sorted(signal.constants)
    ['constant_signal_sigma']

.. diataxis: explanation
.. status: implemented

How a distribution's terms enter the likelihood
-----------------------------------------------

A distribution implements ``likelihood(context)``, its unnormalized
probability density, and optionally ``log_likelihood(context)`` for an
analytic log form. ``expression()`` and ``log_expression()`` add the
normalization over the observables in the context, so tests and direct use
of a distribution get the normalized density.

Constraint terms do not belong in a distribution's density: a likelihood
lists its constraint distributions in ``aux_distributions``, and
:attr:`~pyhs3.Model.log_prob` adds each listed term, as often as it is
listed. Terms that enter the likelihood once per channel, like the extended
Poisson yield term of a :class:`~pyhs3.distributions.MixtureDist`, which
involves the observed event count, are declared through
:meth:`~pyhs3.distributions.Distribution.log_prob_terms`.

Not every term a distribution contributes to the joint log-likelihood is a
per-event log-density. ``log_prob_terms(expressions, log_expressions,
distributions)`` lets a distribution describe its contributions
structurally, returning a :class:`~pyhs3.distributions.core.LogProbTerms`
with two kinds of terms:

- ``per_event``: log-density terms evaluated on every entry and summed over
  events (with per-event weights applied when present);
- ``channel``: terms added once per channel (e.g. the ``-nu`` yield term of
  an extended ``MixtureDist``).

The default implementation returns a single per-event term, the
distribution's log-density, which is correct for most distributions.
:class:`~pyhs3.distributions.ProductDist` overrides it to collect the terms
of every factor, delegating to each factor's own ``log_prob_terms``, so
composition nests: paired with data, a product is a plain product on every
entry, so a factor of parameters alone enters once per entry.
``MixtureDist`` overrides it to contribute the extended yield term.
:attr:`~pyhs3.Model.log_prob` calls this hook for each channel and owns the
assembly (event weighting and summing), so a distribution type with
channel-level terms overrides ``log_prob_terms()``, never ``Model.log_prob``
itself.
