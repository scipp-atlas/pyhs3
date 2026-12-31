.. diataxis: explanation
.. status: implemented

Comparing Absolute NLL Values with RooFit
=========================================

The negative log-likelihood ``-model.log_prob`` (see
:attr:`~pyhs3.Model.log_prob`, which returns the log-likelihood) can differ from
the value RooFit or quickFit reports for the same workspace and dataset. The
difference is a constant that does not depend on any parameter. pyhs3 keeps
its convention in both cases below, and this page explains where each constant
comes from so you can reconcile absolute values.

Fits, profile scans, and :math:`\Delta\mathrm{NLL}` intervals are unaffected:
a constant added to the NLL moves the minimum's value, not its location or
the difference between two points. Only a comparison of absolute NLL values
sees the offset.

Simultaneous distributions over several channels
------------------------------------------------

RooFit's ``RooSimultaneous`` treats the index category as an observable and
normalizes over the observable ``x`` and the category ``idx`` together. With
channel densities :math:`f_c(x)` that each integrate to one over ``x``, the
normalization is

.. math::

   Z = \sum_{c} \int f_c(x)\,\mathrm{d}x = n_\text{channels},

so RooFit's density is :math:`p(x, c) = f_c(x) / n_\text{channels}`. Each
event contributes an extra :math:`\ln n_\text{channels}` to RooFit's NLL:

.. math::

   \mathrm{NLL}_\text{RooFit} = \mathrm{NLL}_\text{pyhs3} + W \ln n_\text{channels},

where :math:`W` is the sum of the event weights of the dataset. :math:`W` is
the weighted sum, not the number of entries: an entry with weight
:math:`10^{-9}` adds almost nothing, so RooFit padding or "ghost" entries
barely change :math:`W`. For example, :math:`W = 642` across 14 channels gives
:math:`642 \ln 14 \approx 1694.3`.

pyhs3 does not apply this normalization because the combined distribution of
the HS3 specification is a plain product over its channels. Its category keys
"introduce no variable or observable", so nothing in the likelihood encodes a
channel count to divide by. See the combined distribution in the
`HS3 composite distributions chapter
<https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/master/docs/chapters/2.1.2_composite_distributions.md>`_.

Extended unbinned data
----------------------

For an extended unbinned distribution with :math:`N` events and expected yield
:math:`\nu`, the HS3 specification writes the event-count term as
:math:`\mathrm{Poisson}(N \mid \nu)`, which contains :math:`-\ln N!` in the
log-likelihood. With event weights :math:`w_k` the term is
:math:`\nu^W e^{-\nu} / \Gamma(W+1)` with :math:`W = \sum_k w_k`, which contains
:math:`-\ln \Gamma(W+1)`. pyhs3 omits both terms, as RooFit does. An extended
mixture contributes :math:`\sum_j w_j \ln \sum_i c_i f_i(x_j) - \nu` (see
:meth:`pyhs3.distributions.MixtureDist.log_prob_terms`; :math:`w_j = 1` for
unweighted data), and the Poisson point processes
(:meth:`pyhs3.distributions.RateExtendedDist.log_prob_terms` and
:meth:`pyhs3.distributions.RateDensityDist.log_prob_terms`) omit the same
term, so the pyhs3 NLL differs from the specification's literal
form by :math:`\ln N!`, or :math:`\ln \Gamma(W+1)` for weighted data, per
extended unbinned dataset. This constant is the same one RooFit omits, so it
does not add to the RooFit offset above.

The specification allows an implementation to omit these parameter-independent
terms if it documents the omission; this section is that documentation. See
`Contribution of a pairing
<https://hep-statistics-serialization-standard.github.io/chapters/2.4_likelihoods/#sec:likelihood-pairings>`_
in the HS3 likelihoods chapter, which also states the weighted form below.

Weighted data enters as :math:`\sum_k w_k \ln f(x_k)`, without dividing by
:math:`\sum_k w_k` and without a :math:`\sum_k w_k^2` rescaling, which matches
RooFit's weighted NLL.

To compute an NLL to compare against a RooFit value, see
:doc:`/howto/evaluate_model`.
