==================
PDF Normalization
==================

.. currentmodule:: pyhs3

Overview
========

In pyhs3, **all continuous distributions are automatically normalized** over the domain of their observables. This ensures that probability density functions (PDFs) integrate to 1.0 over the specified observable range, making them proper probability distributions.

Mathematical Formulation
========================

For a single observable :math:`x` with domain :math:`[x_{\min}, x_{\max}]`, the normalized PDF is:

.. math::

    f_{\text{norm}}(x) = \frac{f(x)}{\int_{x_{\min}}^{x_{\max}} f(x)\,dx}

where :math:`f(x)` is the raw (unnormalized) likelihood and the denominator is the normalization constant :math:`Z`.

For multi-dimensional distributions with observables :math:`x` and :math:`y`, normalization uses the N-dimensional integral:

.. math::

    Z = \int_{x_{\min}}^{x_{\max}} \int_{y_{\min}}^{y_{\max}} f(x,y)\,dx\,dy

pyhs3 computes this via nested Gauss-Legendre quadrature using Fubini's theorem, treating the inner integral as a function to be integrated over.

See :func:`~pyhs3.normalization.gauss_legendre_integral` for the implementation details.

pyhs3 Behavior
==============

When you create a model with observables, pyhs3 automatically normalizes distributions:

- **With observables**: Distributions are normalized over the observable domain
- **Without observables**: Distributions remain unnormalized (raw likelihood)
- **HistFactory distributions**: Explicitly opt out of normalization (already normalized by design)

Example: Effect of Normalization
=================================

Let's see how normalization affects a Gaussian distribution over a finite domain:

.. doctest::

   >>> from pyhs3 import Model
   >>> from pyhs3.distributions.basic import GaussianDist
   >>> from pyhs3.parameter_context import ParameterContext
   >>> from pyhs3.parameter_points import ParameterSet, ParameterPoint
   >>> from pyhs3.distributions import Distributions
   >>> from pyhs3.functions import Functions
   >>> from pyhs3.context import Context
   >>> import pytensor.tensor as pt
   >>> import warnings
   >>> from pytensor.compile.maker import function
   >>> import numpy as np
   >>> from scipy.integrate import quad
   >>>
   >>> # Create a GaussianDist
   >>> gaussian = GaussianDist(name="signal", mean="mu", sigma="sigma", x="x")
   >>>
   >>> # Model WITH observables - normalized
   >>> model_norm = Model(
   ...     context=ParameterContext(
   ...         parameter_set=ParameterSet(
   ...             name="default",
   ...             parameters=[
   ...                 ParameterPoint(name="mu", value=130.0),
   ...                 ParameterPoint(name="sigma", value=10.0),
   ...             ],
   ...         ),
   ...     ),
   ...     distributions=Distributions([gaussian]),
   ...     functions=Functions([]),
   ...     observables={"x": (100.0, 160.0)},  # Finite domain
   ...     progress=False,
   ... )
   >>>
   >>> # Model WITHOUT observables - raw PDF
   >>> with warnings.catch_warnings(record=True) as w:
   ...     warnings.simplefilter("always")
   ...     model_unnorm = Model(
   ...         context=ParameterContext(
   ...             parameter_set=ParameterSet(
   ...                 name="default",
   ...                 parameters=[
   ...                     ParameterPoint(name="x", value=100.0, kind=pt.vector),
   ...                     ParameterPoint(name="mu", value=130.0),
   ...                     ParameterPoint(name="sigma", value=10.0),
   ...                 ],
   ...             ),
   ...         ),
   ...         distributions=Distributions([gaussian]),
   ...         functions=Functions([]),
   ...         observables=None,  # No observables
   ...         progress=False,
   ...     )
   ...
   >>>
   >>> # Compare the expressions using pytensor printing
   >>> from pytensor.printing import pp
   >>> expr_norm = model_norm.distributions["signal"]
   >>> expr_unnorm = model_unnorm.distributions["signal"]
   >>>
   >>> # The normalized version divides by the integral, which the Gaussian evaluates exactly with erfc
   >>> "Erfc" in pp(expr_norm)
   True
   >>> "Erfc" in pp(expr_unnorm)  # No normalization integral in the raw PDF
   False
   >>>
   >>> # Verify normalization: integral over [100, 160] = 1.0
   >>> x_var = model_norm.parameters["x"]
   >>> mu_var = model_norm.parameters["mu"]
   >>> sigma_var = model_norm.parameters["sigma"]
   >>> f_norm = function([x_var, mu_var, sigma_var], expr_norm)
   >>> xs = np.linspace(100, 160, 10000)
   >>> ys = f_norm(xs, 130.0, 10.0).squeeze()
   >>> integral_norm = np.trapezoid(ys, xs)
   >>> abs(integral_norm - 1.0) < 1e-5  # Normalized PDF integrates to 1
   np.True_
   >>>
   >>> # Raw PDF integrates to something less than 1 over finite domain
   >>> x_var_u = model_unnorm.parameters["x"]
   >>> mu_var_u = model_unnorm.parameters["mu"]
   >>> sigma_var_u = model_unnorm.parameters["sigma"]
   >>> f_unnorm = function([x_var_u, mu_var_u, sigma_var_u], expr_unnorm)
   >>> ys_unnorm = f_unnorm(xs, 130.0, 10.0).squeeze()
   >>> integral_unnorm = np.trapezoid(ys_unnorm, xs)
   >>> 0.99 < integral_unnorm < 1.0  # Gaussian over [100, 160] is almost all of the probability
   np.True_
   >>> abs(integral_unnorm - 1.0) > 1e-5  # But not exactly 1.0
   np.True_

Providing Analytical Normalization
===================================

Distributions can provide analytical normalization expressions to avoid numerical integration. Override the ``normalization_expression()`` method to return the antiderivative :math:`F(x)`:

.. doctest::

   >>> from pyhs3.distributions.core import Distribution
   >>> from pyhs3.context import Context
   >>> from pyhs3.typing.aliases import TensorVar
   >>> import pytensor.tensor as pt
   >>> from typing import Literal, ClassVar
   >>> from pydantic import Field, ConfigDict
   >>>
   >>> class LinearDist(Distribution):
   ...     """Distribution with f(x) = x."""
   ...     _parameters: ClassVar = {"x": "x"}
   ...     model_config = ConfigDict(arbitrary_types_allowed=True, serialize_by_alias=True)
   ...     type: Literal["linear_dist"] = Field(default="linear_dist", repr=False)
   ...     def likelihood(self, context: Context) -> TensorVar:
   ...         return context["x"]
   ...     def normalization_expression(
   ...         self, context: Context, observable_name: str
   ...     ) -> TensorVar:
   ...         # Return the antiderivative F(x) = x^2/2
   ...         observable = context[observable_name]
   ...         return observable**2 / 2.0
   ...
   >>>
   >>> # Verify the distribution normalizes correctly
   >>> dist = LinearDist(name="linear", expression="x")
   >>> x_var = pt.vector("x")
   >>> from pyhs3.context import Context
   >>> context = Context(parameters={"x": x_var}, observables={"x": (0, 10)})
   >>> expr = dist.expression(context)
   >>> from pytensor.compile.maker import function
   >>> f = function([x_var], expr)
   >>> xs = np.linspace(0, 10, 10000)
   >>> ys = f(xs)
   >>> integral = np.trapezoid(ys, xs)
   >>> abs(integral - 1.0) < 1e-10  # Perfectly normalized
   np.True_

The framework automatically evaluates :math:`F(x_{\max}) - F(x_{\min})` using the antiderivative you provide. You only need to return the expression—the framework handles bound substitution via ``clone_replace``.

Default Numerical Integration
==============================

When ``normalization_expression()`` returns ``None`` (the default), pyhs3 uses 64-point Gauss-Legendre quadrature to compute the normalization integral numerically. The implementation uses vectorized Gauss-Legendre quadrature that evaluates the distribution at all quadrature points simultaneously, enabling efficient batched computation.

See :func:`~pyhs3.normalization.gauss_legendre_integral` for the implementation details.

Opting Out of Normalization
============================

HistFactory distributions are already normalized by design (binned data with expected counts), so they explicitly opt out by setting ``_normalizable = False``. When this flag is False, the normalization machinery is skipped entirely, and the distribution returns its raw likelihood.

See :class:`~pyhs3.distributions.histfactory.HistFactoryDistChannel` for the implementation.

Integration with Workspace
===========================

The ``Workspace`` class automatically extracts observable domains from data objects when creating a model. When you define data with axes (e.g., ``BinnedData`` with ``axes=[{"name": "x", "min": 100.0, "max": 160.0, "nbins": 60}]``), the workspace identifies ``x`` as an observable with bounds ``(100, 160)`` and passes this to the model.

Observable parameters are automatically created as 1D vectors (``pt.vector``) to support batched evaluation and numerical integration. Non-observable parameters remain scalars. If a ``ParameterPoint`` explicitly sets ``kind=pt.scalar`` for an observable, the override is respected but a warning is emitted.

The model will then normalize all distributions over :math:`x \in [100, 160]` without requiring explicit ``observables`` specification.

A continuous data axis may omit ``min`` or ``max``, which makes its domain unbounded on that side. The HS3 standard then normalizes over the natural support of the distribution on that side (`Normalization range <https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1_distributions.md>`_), the real line for a Gaussian and the non-negative reals for an exponential. pyhs3 does not model the natural support of a distribution, so normalizing over an unbounded observable raises ``NotImplementedError``: give the axis both bounds. See :func:`~pyhs3.normalization.require_finite_bounds`.

See :class:`~pyhs3.workspace.Workspace` for more details on observable extraction.

See Also
========

- :doc:`defining_components` - Distribution architecture and implementation
- :doc:`architecture` - Overall pyhs3 design patterns
- :doc:`/explanation/building_a_model` - How pyhs3 builds a model
- :class:`~pyhs3.distributions.Distribution` - Base distribution class
- :func:`~pyhs3.normalization.gauss_legendre_integral` - Numerical integration routine
