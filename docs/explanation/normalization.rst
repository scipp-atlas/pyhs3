.. diataxis: explanation
.. status: implemented

==================
PDF Normalization
==================

.. currentmodule:: pyhs3

A distribution in pyhs3 implements its density up to a constant factor, and
the model divides it by its integral over the observable's domain, so that
the density integrates to 1 over the range the data covers. This page
explains when that normalization applies, how pyhs3 computes the integral,
and where its limits are.

Mathematical formulation
========================

For an observable :math:`x` with domain :math:`[x_{\min}, x_{\max}]`, the
normalized density is

.. math::

    f_{\text{norm}}(x) = \frac{f(x)}{Z}, \qquad
    Z = \int_{x_{\min}}^{x_{\max}} f(x)\,dx

where :math:`f(x)` is the distribution's raw density, its ``likelihood()``,
and :math:`Z` is the normalization constant.

pyhs3 normalizes over one observable at a time. A distribution that depends
on more than one observable of the model raises ``NotImplementedError``
(`#214 <https://github.com/scipp-atlas/pyhs3/issues/214>`_), and so does one
that depends on an observable only through a function, where it is not
decided whether to normalize over that observable or condition on it
(`#396 <https://github.com/scipp-atlas/pyhs3/issues/396>`_).

:class:`~pyhs3.distributions.MultivariateNormalDist` is the one
distribution with several variates. Its density is normalized in closed form
over the real line in every variate, so it needs no integral when none of
its variates has a bounded range: give its data axes neither ``min`` nor
``max``. A bounded range on any variate raises the same
``NotImplementedError``, since the integral of a correlated normal density
over a box has no closed form.

When normalization applies
==========================

A distribution is normalized over an observable when both hold:

- The model has bounds for the observable. A model built from a workspace
  takes them from the axes of the data that the likelihood pairs with its
  distributions (see `Observables from a workspace`_). A model built without
  observables leaves every distribution unnormalized.
- The distribution depends on the observable, as one of its parameters or
  through a function of it.

A distribution class that is normalized by construction opts out by setting
``_normalizable = False``, so the model returns its raw density:

- :class:`~pyhs3.distributions.HistFactoryDistChannel`, whose expected bin
  counts are a binned model, not a density to integrate.
- The bin-count distributions
  (:class:`~pyhs3.distributions.BinCountsDistribution`), whose bin rates are
  already integrals of a density over each bin.
- :class:`~pyhs3.distributions.RateExtendedDist`, whose density per entry
  is that of its underlying distribution, normalized over its own
  observable.
- :class:`~pyhs3.distributions.UniformDist`, whose density is already
  :math:`1/(x_{\max} - x_{\min})`.
- :class:`~pyhs3.distributions.MixtureDist`,
  :class:`~pyhs3.distributions.ProductDist`,
  :class:`~pyhs3.distributions.CombinedDist` and
  :class:`~pyhs3.distributions.ArrayDist`, whose components are normalized
  densities already, each over its own observables.

Example: the effect of normalization
------------------------------------

A Gaussian with mean 130 and width 10 puts almost all, but not all, of its
probability inside :math:`[100, 160]`. With ``x`` as an observable on that
range, the model divides the density by the integral, which the Gaussian
computes exactly with ``erfc``. Without observables, the model keeps the raw
density, and its integral over the range falls short of 1:

.. doctest::

   >>> import warnings
   >>> import numpy as np
   >>> import pytensor.tensor as pt
   >>> from pytensor.compile.maker import function
   >>> from pytensor.printing import pp
   >>> from pyhs3 import Model
   >>> from pyhs3.distributions import Distributions
   >>> from pyhs3.distributions.basic import GaussianDist
   >>> from pyhs3.functions import Functions
   >>> from pyhs3.parameter_context import ParameterContext
   >>> from pyhs3.parameter_points import ParameterSet, ParameterPoint
   >>>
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
   >>> # Model WITHOUT observables - raw PDF; x is made a vector by hand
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
   >>> expr_norm = model_norm.distributions["signal"]
   >>> expr_unnorm = model_unnorm.distributions["signal"]
   >>> "Erfc" in pp(expr_norm)  # the analytic normalization integral
   True
   >>> "Erfc" in pp(expr_unnorm)  # No normalization integral in the raw PDF
   False
   >>>
   >>> # Integrate both over [100, 160] with the trapezoid rule
   >>> xs = np.linspace(100, 160, 10000)  # shape (10000,)
   >>> f_norm = function([model_norm.parameters[n] for n in ("x", "mu", "sigma")], expr_norm)
   >>> ys = f_norm(xs, 130.0, 10.0).squeeze()  # (10000, 1) -> (10000,)
   >>> abs(np.trapezoid(ys, xs) - 1.0) < 1e-5
   np.True_
   >>> f_unnorm = function(
   ...     [model_unnorm.parameters[n] for n in ("x", "mu", "sigma")], expr_unnorm
   ... )
   >>> ys_unnorm = f_unnorm(xs, 130.0, 10.0).squeeze()  # (1, 10000) -> (10000,)
   >>> 0.99 < np.trapezoid(ys_unnorm, xs) < 1.0 - 1e-5
   np.True_

How pyhs3 computes the integral
===============================

The model computes :math:`Z` symbolically, as part of the distribution's
graph, in one of two ways:

- **Analytically**, when the distribution's ``normalization_expression()``
  returns an antiderivative :math:`F(x)`. The model substitutes the bounds
  and uses :math:`Z = F(x_{\max}) - F(x_{\min})`. An antiderivative in
  :math:`x` assumes the distribution's other parameters do not depend on
  :math:`x`, so a built-in distribution with an antiderivative returns
  ``None`` instead when one of them does. To provide one for your own
  distribution, see "Provide an analytic normalization" in
  :doc:`/defining_components`.
- **Numerically**, when ``normalization_expression()`` returns ``None``, the
  default. The model integrates ``likelihood()`` with 64-point
  Gauss-Legendre quadrature, which evaluates the density at all 64 nodes in
  one vectorized expression; see
  :func:`~pyhs3.normalization.gauss_legendre_integral`.

The log-density, :meth:`~pyhs3.distributions.Distribution.log_expression`,
subtracts :math:`\log Z` from ``log_likelihood()`` instead of taking the log
of the normalized density, so it stays finite where the density underflows.
:math:`Z` itself is computed in probability space: it is a sum of positive
terms and does not underflow the way a density far from its mode does.
The exception is :class:`~pyhs3.distributions.LogDensityFunctionDist`: it
gives a density by its logarithm :math:`g`, and :math:`e^{g}` can overflow or
underflow on the whole range, so it computes :math:`\log Z` in log space with
:func:`~pyhs3.normalization.gauss_legendre_log_integral`.

The bounds are fixed when the model is built, so :math:`Z` does not change
when you evaluate the model at different data.

Observables from a workspace
============================

:meth:`~pyhs3.Workspace.model` takes the observables and their bounds from
the data axes of a likelihood:

- Built from an analysis or a likelihood, the model uses the axes of the
  data that likelihood pairs with its distributions. An axis
  ``{"name": "x", "min": 100.0, "max": 160.0, "nbins": 60}`` makes ``x`` an
  observable on :math:`[100, 160]`.
- Built from a domain alone, the model uses the axes that every likelihood
  of the workspace implies, and raises ``ValueError`` if two likelihoods
  imply different ones. A workspace without likelihoods gives a model
  without observables.

An observable is also a vector input of the model rather than a scalar; see
:doc:`/explanation/broadcasting`.

A continuous data axis may omit ``min`` or ``max``, which makes its domain
unbounded on that side. The HS3 standard then normalizes over the natural
support of the distribution on that side (`Normalization range
<https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1_distributions.md>`_),
the real line for a Gaussian and the non-negative reals for an exponential.
pyhs3 does not model the natural support of a distribution, so normalizing
over an unbounded observable raises ``NotImplementedError``: give the axis
both bounds. See :func:`~pyhs3.normalization.require_finite_bounds`. The
exception is ``multivariate_normal_dist``, whose natural support pyhs3 does
model: its axes need neither bound.

Ranges from the analysis domains
================================

A variate with no data axis, such as the ``x`` of a constraint term in
``aux_distributions``, takes its range from the axis of that name in the
domains of the analysis, per the same section of the HS3 standard. A model
built from an analysis passes those ranges to
:class:`~pyhs3.Model` as ``normalization_ranges``. Unlike observables, these
names stay scalar inputs.

The domain range applies only to a field the distribution declares as a
variate, in :attr:`~pyhs3.distributions.Distribution.variates`, so the domain
axis of a Gaussian's ``mean`` never enters its normalization. Every built-in
one-dimensional distribution declares its variate, such as the ``x`` of
``poisson_dist`` or the ``m`` of ``crystalball_dist``, and
``multivariate_normal_dist`` declares each entry of its ``x``. Composite,
HistFactory, bin-count and other multi-dimensional distributions, and
``generic_dist`` and ``density_function_dist``, declare none and are
normalized over their observables only. A ``poisson_dist`` or
``poisson_continuous_dist`` sums its mass over the integers in the range
instead of integrating it. Every other distribution computes :math:`Z` over
the range as it does over an observable, analytically or by quadrature (see
`How pyhs3 computes the integral`_). A fixed axis, or an
axis with neither bound, gives no range, and the distribution keeps its
natural support. An axis bounded on one side only raises
``NotImplementedError``, as an unbounded data axis does. The likelihood and
domain targets of :meth:`~pyhs3.Workspace.model` have no analysis, so they
take no ranges from domains.

A constraint term normalized over a domain range by an analytic integral,
such as a ``gaussian_dist`` or ``poisson_dist`` term, still sums with the
other constraint terms of its type from one evaluation on stacked inputs (see
:meth:`~pyhs3.distributions.Distribution.stackable`): each ranged term
subtracts the log of its own analytic normalization integral, a scalar like
the term, and the model lifts the matching operations of the terms,
normalization included, into operations on stacked inputs. A term without a
range subtracts nothing. A ranged term normalized by quadrature, such as a
``lognormal_dist`` term, is built on its own.

See also
========

- :doc:`/defining_components` - writing a distribution, including its
  normalization
- :doc:`/explanation/building_a_model` - how pyhs3 builds a model
- :class:`~pyhs3.distributions.Distribution` - base distribution class
