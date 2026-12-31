"""
HistFactory prediction: the ``histfactory`` function and ``histfactory_dist``.

Provides :class:`HistFactoryPrediction`, the binned prediction from samples
and modifiers that both HS3 types share, and :class:`HistFactoryDistChannel`,
the ``histfactory_dist`` observation model over it. The ``histfactory``
function is :class:`~pyhs3.functions.HistFactoryFunction`.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal, cast

import hist
import numpy as np
import pytensor.tensor as pt
from pydantic import Field, PrivateAttr, model_validator

from pyhs3.axes import BinnedAxes
from pyhs3.base import Evaluable, HasDependencies, HasInternalNodes
from pyhs3.context import Context
from pyhs3.distributions.core import Distribution
from pyhs3.distributions.histfactory.interpolations import Interpolation
from pyhs3.distributions.histfactory.kernel import HistFactoryKernel
from pyhs3.distributions.histfactory.modifiers import (
    HistoSysModifier,
    InterpolatedModifier,
    Modifier,
    ParametersModifier,
)
from pyhs3.distributions.histfactory.samples import Sample, Samples
from pyhs3.typing.aliases import TensorVar


class ModifierNode(HasDependencies):
    """Wrapper giving a modifier a globally unique name for the dependency graph.

    Modifiers can share the same name across samples/types (e.g., a ``Lumi``
    modifier appearing in several places), or have no name, but the
    dependency graph requires unique node identifiers.  This lightweight
    wrapper provides the unique name while delegating all functionality to
    the wrapped modifier.
    """

    def __init__(self, name: str, modifier: Modifier):
        """Store the unique node name and the wrapped modifier."""
        self.name = name
        self._modifier = modifier

    @property
    def dependencies(self) -> set[str]:
        """Parameter names the wrapped modifier depends on."""
        return self._modifier.dependencies


# The shared base of HistFactoryFunction and HistFactoryDistChannel, which
# implement _expression; it is not instantiated on its own.
class HistFactoryPrediction(Evaluable, HasInternalNodes):  # pylint: disable=abstract-method
    r"""
    The expected bin yields of a HistFactory channel, from its samples and modifiers.

    Shared by the HS3 ``histfactory`` function, whose value these yields are,
    and ``histfactory_dist``, which adds the Poisson observation model. HS3
    v0.3
    (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.3_histfactory.md):
    "Both representations use the samples, modifiers and constraint terms
    [...]; their ``type`` entries differ."

    The prediction for a binned region is given as:

    .. math::

        \lambda(x) = \sum_{s \in \text{samples}} \left[
            \left( d_s(x) + \sum_{\delta \in M_\delta} \delta(x,\theta_\delta) \right)
            \prod_{\kappa \in M_\kappa} \kappa(x,\theta_\kappa)
        \right]

    where:
        - :math:`d_s(x)` is the nominal prediction for sample :math:`s`
        - :math:`M_\delta` are additive modifiers (histosys with an interpolation of type ``add``)
        - :math:`M_\kappa` are multiplicative modifiers (normfactor, normsys, shapefactor,
          histosys with an interpolation of type ``mult``, etc.)

    **Constraints:**
        Each modifier names the constraint distribution of each of its
        ``parameters`` in ``constraints``. The prediction adds no constraint
        term: a likelihood containing it lists the constraint distributions,
        e.g. in its ``aux_distributions``.

    **Interpolation:**
        Each ``histosys`` and ``normsys`` modifier responds to its parameter as
        its ``interpolation`` descriptor says, or, without one, as the
        channel's ``default_interpolation`` says. A channel with such a
        modifier and neither fails validation: HS3 v0.3 gives no default.

    **Evaluation:**
        The modifiers are held as data, index arrays and coefficient tables,
        by a :class:`~pyhs3.distributions.histfactory.kernel.HistFactoryKernel`,
        so the graph of the yields does not grow with the number of modifier
        entries. When a parameter of the modifiers is not a scalar, each
        modifier entry is built as its own subgraph instead.

    Parameters:
        axes (list): Array of axis definitions with binning information
        default_interpolation: Interpolation descriptor for the ``histosys``
            and ``normsys`` modifiers that give none
        samples (list): Array of sample definitions with data and modifiers

    Supported Modifiers:
        - normfactor: Multiplicative scaling by parameter value
        - normsys: Multiplicative systematic with hi/lo interpolation
        - histosys: Correlated shape systematic, additive or multiplicative
          as the type of its interpolation says
        - shapefactor: Uncorrelated multiplicative bin-by-bin scaling
        - staterror: Statistical uncertainty, evaluated like a shapefactor

    Modifier Naming in Dependency Graph:
        The ``name`` of a sample and of a modifier is optional in HS3 v0.3, so
        each modifier's node in the dependency graph is named by its position:
        ``{dist_name}/{sample_index}/{modifier_index}/{modifier_type}``.
        Document names cannot contain ``/``, so these never clash with them.

        This design distinguishes individual modifier instances while allowing parameters
        to indicate correlation - modifiers sharing the same parameter name are correlated.

        Example: The first modifier of the second sample of channel "SR", a
        normsys, is the graph node "SR/1/0/normsys".
    """

    axes: BinnedAxes = Field(..., json_schema_extra={"preprocess": False})
    default_interpolation: Interpolation | None = Field(
        default=None,
        json_schema_extra={"preprocess": False},
        exclude_if=lambda v: v is None,
    )
    samples: Samples = Field(..., json_schema_extra={"preprocess": False})

    @model_validator(mode="after")
    def _resolve_interpolations(self) -> HistFactoryPrediction:
        """Give each ``histosys`` and ``normsys`` modifier its interpolation.

        A modifier without its own ``interpolation`` takes the channel's
        ``default_interpolation``; HS3 v0.3 requires one of the two.
        """
        for sample, label in zip(self.samples, self.samples.labels(), strict=True):
            for mod in sample.modifiers:
                if not isinstance(mod, InterpolatedModifier):
                    continue
                try:
                    mod.resolve_interpolation(self.default_interpolation)
                except ValueError as err:
                    msg = f"In sample {label!r} of channel '{self.name}': {err}"
                    raise ValueError(msg) from err
        return self

    @model_validator(mode="after")
    def _validate_per_bin_parameters(self) -> HistFactoryPrediction:
        """A ``shapefactor`` or ``staterror`` has one parameter for each bin,
        and a ``histosys`` one ``hi`` and one ``lo`` entry for each bin.

        A ``histosys`` array of length 1 would otherwise broadcast to every
        bin when the graph is built.
        """
        total_bins = self.axes.get_total_bins()
        for sample, label in zip(self.samples, self.samples.labels(), strict=True):
            for mod in sample.modifiers:
                if isinstance(mod, ParametersModifier):
                    count, what = len(mod.parameters), "parameters"
                elif isinstance(mod, HistoSysModifier):
                    # HistoSysData already requires len(hi) == len(lo).
                    count, what = len(mod.data.hi.contents), "hi/lo entries"
                else:
                    continue
                if count != total_bins:
                    msg = (
                        f"{mod.type} modifier {mod.label} in sample "
                        f"{label!r} of channel '{self.name}' has "
                        f"{count} {what} for {total_bins} bins"
                    )
                    raise ValueError(msg)
        return self

    def get_internal_nodes(self) -> list[Any]:
        """
        Return all internal nodes that need to be in the dependency graph.

        Modifiers can have the same name across different samples/types (e.g., "Lumi"
        appearing in multiple places), or none, but the dependency graph requires unique node
        identifiers. We create wrapper objects that provide unique names while
        delegating to the original modifier's functionality.
        """
        nodes = []

        for sample_index, sample in enumerate(self.samples):
            for modifier_index, modifier in enumerate(sample.modifiers):
                # Unique node name from positions, as names are optional:
                # {dist_name}/{sample_index}/{modifier_index}/{modifier_type}
                node_name = (
                    f"{self.name}/{sample_index}/{modifier_index}/{modifier.type}"
                )

                nodes.append(ModifierNode(node_name, modifier))

        return nodes

    @property
    def parameters(self) -> set[str]:
        """Return all parameters the modifiers of this prediction use."""
        return self.modifier_parameters

    @property
    def modifier_parameters(self) -> set[str]:
        """The parameters the modifiers of this prediction use."""
        params = set()
        for sample in self.samples:
            for modifier in sample.modifiers:
                params.update(modifier.dependencies)
        return params

    def _get_total_bins(self) -> int:
        """Calculate total number of bins across all axes."""
        return self.axes.get_total_bins()

    def _compute_expected_rates(self, context: Context, total_bins: int) -> TensorVar:
        """
        Compute expected event rates for all bins.

        Applies all modifiers to sample predictions to get final rates, with
        :meth:`_compute_expected_rates_vectorised` when every parameter of the
        modifiers is a scalar, else with
        :meth:`_compute_expected_rates_per_entry`: the kernel gathers the
        parameters into one vector, which a non-scalar parameter does not fit.
        """
        if self.vectorisable(context):
            return self._compute_expected_rates_vectorised(context)
        return self._compute_expected_rates_per_entry(context, total_bins)

    def vectorisable(self, context: Context) -> bool:
        """Whether a :class:`~pyhs3.distributions.histfactory.kernel.HistFactoryKernel` can hold the channel.

        The kernel gathers the parameters into one vector, which a non-scalar
        parameter does not fit.
        """
        return all(context[name].ndim == 0 for name in self.modifier_parameters)

    def add_to_kernel(self, kernel: HistFactoryKernel) -> None:
        """Add the channel, its samples and their modifiers, to ``kernel``."""
        total_bins = self._get_total_bins()
        labels = self.samples.labels()
        # (S, B) nominal yields.
        nominal = np.array(
            [
                self._sample_contents(sample, label, total_bins)
                for sample, label in zip(self.samples, labels, strict=True)
            ],
            dtype=np.float64,
        ).reshape((len(labels), total_bins))
        channel = kernel.add_channel(nominal)
        for index, sample in enumerate(self.samples):
            for modifier in sample.modifiers:
                modifier.add_to_kernel(channel, index)

    def _compute_expected_rates_vectorised(self, context: Context) -> TensorVar:
        """Expected rates of all bins from the channel's modifiers held as data.

        Every modifier registers itself with a
        :class:`~pyhs3.distributions.histfactory.kernel.HistFactoryKernel`, which
        builds the rates with a graph that does not grow with the number of
        modifier entries. Every parameter in ``context`` must be a scalar.

        Returns:
            PyTensor expression of shape ``(B,)``.
        """
        kernel = HistFactoryKernel()
        self.add_to_kernel(kernel)
        return kernel.rates(context)

    def _compute_expected_rates_per_entry(
        self, context: Context, total_bins: int
    ) -> TensorVar:
        """Expected rates of all bins, each modifier entry built as its own subgraph.

        The reference for :meth:`_compute_expected_rates_vectorised`, and the
        path for non-scalar parameters.
        """
        # Start with zeros for total prediction
        total_rates = pt.zeros(total_bins)

        # Process each sample
        for sample, label in zip(self.samples, self.samples.labels(), strict=True):
            sample_rates = self._process_sample(context, sample, label, total_bins)
            total_rates = total_rates + sample_rates

        return cast(TensorVar, total_rates)

    @staticmethod
    def _sample_contents(sample: Sample, label: str, total_bins: int) -> list[float]:
        """The sample's nominal contents, which must have ``total_bins`` entries."""
        contents = sample.data.contents
        if len(contents) != total_bins:
            msg = f"Sample {label!r} has {len(contents)} bins, expected {total_bins}"
            raise ValueError(msg)
        return contents

    def _process_sample(
        self, context: Context, sample: Sample, label: str, total_bins: int
    ) -> TensorVar:
        """Process a single sample with its modifiers.

        The HistFactory formula is lambda = (N + sum(delta_histosys(N))) * prod(kappa_multiplicative).
        Additive variations (histosys) must each be computed against the sample
        nominal N, then summed; multiplicative modifiers apply to the combined
        result. Applying modifiers sequentially against accumulating rates would
        cause histosys to compute its variation against already-scaled rates,
        violating the formula when a multiplicative modifier precedes it.
        ``label`` names the sample in messages, from
        :meth:`~pyhs3.distributions.histfactory.samples.Samples.labels`.
        """
        contents = self._sample_contents(sample, label, total_bins)

        nominal_rates = pt.as_tensor_variable(contents)

        # Pass 1: accumulate additive variations against the nominal.
        # modifier.apply(ctx, nominal) returns nominal + variation; subtract to
        # isolate the variation so multiple histosys modifiers each reference
        # the same nominal rather than each other's output.
        additive_sum = pt.zeros(total_bins)
        for modifier in sample.modifiers:
            if modifier.is_additive:
                additive_sum = additive_sum + (
                    modifier.apply(context, nominal_rates) - nominal_rates
                )

        rates = nominal_rates + additive_sum

        # Pass 2: apply multiplicative modifiers to (nominal + Σ additive).
        # The factor of a multiplicative histosys is the response for
        # (lo, nominal, hi), so it is computed from the nominal, not from the
        # running rates.
        for modifier in sample.modifiers:
            if not modifier.is_multiplicative:
                continue
            if isinstance(modifier, HistoSysModifier):
                rates = rates * modifier.response(context, nominal_rates)
            else:
                rates = modifier.apply(context, rates)

        return cast(TensorVar, rates)


class HistFactoryDistChannel(HistFactoryPrediction, Distribution):
    r"""
    HistFactory probability distribution for a single channel/region.

    The ``histfactory_dist`` of HS3: the Poisson observation model over the
    expected bin yields :math:`\lambda_i` of
    :class:`~pyhs3.distributions.histfactory.HistFactoryPrediction`,

    .. math::

        P(\mathbf{n} \mid \theta) = \prod_i \operatorname{Pois}(n_i \mid \lambda_i(\theta)),

    evaluated as the continuous Poisson distribution, so that non-integer
    counts such as those of an Asimov data set are allowed. It contains no
    constraint term (see :class:`~pyhs3.distributions.histfactory.HistFactoryPrediction`).
    Multiple channels can be combined in a workspace to form a complete
    HistFactory model.

    **Observed Data Convention:**
        Observed data must be provided in the context as ``{name}_observed`` where
        ``name`` is the HistFactory distribution name. This is required for likelihood
        evaluation.
    """

    hs3_since = "0.2"
    hs3_ref = "hs3.histfactory-distribution"

    type: Literal["histfactory_dist"] = "histfactory_dist"
    _normalizable: bool = PrivateAttr(default=False)

    # Per-bin Poisson log-probabilities built by likelihood() (via
    # _build_main_model), reused by log_likelihood() so that a model build
    # calling both methods for the same context does not rebuild the
    # interpolation-spline/per-bin-modifier subgraph (_compute_expected_rates)
    # and the Poisson log-pmf subgraph (_bin_log_probs) a second time.  This is
    # a per-instance cache, and the same HistFactoryDistChannel instance can be
    # reused across multiple Model builds (e.g. Workspace.model() called more
    # than once on the same workspace), each supplying its own Context with
    # fresh parameter tensors.  _cached_context holds the exact Context object
    # that populated the other two fields; callers must check
    # `self._cached_context is context` (object identity, not equality) before
    # trusting them, and refresh all three fields together whenever the cache
    # is (re)populated.
    _cached_context: Context | None = PrivateAttr(default=None)
    _cached_expected_rates: TensorVar | None = PrivateAttr(default=None)
    _cached_bin_log_probs: TensorVar | None = PrivateAttr(default=None)

    def _clear_expression_cache(self) -> None:
        """Release graph-building references retained by the channel cache.

        Direct ``likelihood``/``log_likelihood`` callers still benefit from
        the per-context cache. A :class:`Model` captures the resulting graph,
        however, so keeping the shared workspace channel pointed at that
        model's global ``Context`` would retain the entire graph for as long
        as the workspace lives.
        """
        self._cached_context = None
        self._cached_expected_rates = None
        self._cached_bin_log_probs = None

    # Each channel resolves its observed data by its own name
    # (``<channel>_observed``) and keeps the per-instance caches above, so two
    # channels never share one built expression.
    share_identical_expressions: ClassVar[bool] = False

    @property
    def parameters(self) -> set[str]:
        """Return all parameters used by this HistFactory distribution."""
        # HistFactory distribution requires observed data parameter
        return {*super().parameters, f"{self.name}_observed"}

    def likelihood(self, context: Context) -> TensorVar:
        """
        Build the HistFactory main Poisson likelihood.

        Returns the Poisson probability for observed bin counts vs expected rates.
        The channel has no constraint term: the likelihood lists the
        constraint distributions its modifiers name.

        Args:
            context: Mapping of parameter names to PyTensor variables

        Returns:
            PyTensor expression for the main Poisson model probability
        """
        # Extract binning information
        total_bins = self._get_total_bins()

        # Process all samples and compute expected rates.  Cached so
        # log_likelihood() can reuse this subgraph for the same context
        # instead of rebuilding it.
        expected_rates = self._compute_expected_rates(context, total_bins)
        self._cached_expected_rates = expected_rates
        self._cached_context = context

        # Build main Poisson model for observed data
        return self._build_main_model(context, expected_rates)

    def _bin_log_probs(self, context: Context, expected_rates: TensorVar) -> TensorVar:
        r"""Per-bin Poisson log-probabilities for the observed bin counts.

        Returns:
            PyTensor expression for the per-bin Poisson log-probabilities,
            :math:`\log P(observed_i \mid expected_i)`.
        """
        return poisson_log_pmf(self.observed_counts(context), expected_rates)

    def observed_counts(self, context: Context) -> TensorVar:
        """The observed count of each bin, shape ``(B,)``.

        Observed data must be provided in the context as '{name}_observed' where
        name is the HistFactory distribution name. This is a required parameter
        for likelihood evaluation.
        """
        # Observed data is required - no defensive programming needed
        observed_data_param = f"{self.name}_observed"
        observed_data = context[observed_data_param]

        # Observables are reshaped to (N, 1) by the model builder for broadcasting.
        # Flatten to 1-D here so element-wise Poisson matches the (N,) expected_rates.
        if observed_data.ndim == 2:
            observed_data = observed_data[:, 0]
        # The joint likelihood concatenates the counts of several channels, so
        # a channel with too many counts and one with too few would otherwise
        # pair counts of one channel with rates of the other.
        total_bins = self._get_total_bins()
        n_counts = observed_data.type.shape[0]
        if n_counts is not None and n_counts != total_bins:
            msg = (
                f"Channel {self.name!r} has {total_bins} bins, but its observed "
                f"data has {n_counts} counts"
            )
            raise ValueError(msg)
        return observed_data

    def _build_main_model(
        self, context: Context, expected_rates: TensorVar
    ) -> TensorVar:
        """
        Build the main Poisson model for observed data.

        Observed data must be provided in the context as '{name}_observed' where
        name is the HistFactory distribution name. This is a required parameter
        for likelihood evaluation.

        Returns:
            PyTensor expression for the Poisson probability (not log probability)
        """
        # Cached so log_likelihood() can reuse this subgraph for the same
        # context instead of rebuilding the Poisson log-pmf expression.
        log_probs = self._bin_log_probs(context, expected_rates)
        self._cached_bin_log_probs = log_probs
        self._cached_context = context
        # Convert from log probabilities to probabilities
        probs = pt.exp(log_probs)
        main_prob = pt.prod(probs)

        return cast(TensorVar, main_prob)

    def log_likelihood(self, context: Context) -> TensorVar:
        """Log-space main Poisson likelihood: sum of per-bin Poisson log-pmfs.

        This is the log-space counterpart of :meth:`likelihood`.  Returning the
        sum of per-bin log-probabilities directly avoids the
        ``log(prod(exp(log_probs)))`` round-trip, whose intermediate product
        underflows float64 to ``0.0`` for channels with many bins or large
        expected counts (turning ``log_prob`` into ``-inf``).

        Args:
            context: Mapping of parameter names to PyTensor variables

        Returns:
            PyTensor expression for the summed Poisson log-probability.
        """
        # Reuse the per-bin log-probabilities cached by likelihood() (via
        # _build_main_model) for the same context, if available, to avoid
        # rebuilding the expected-rates and Poisson log-pmf subgraphs.  Only
        # trust the cache when it was populated by this exact context object
        # (see _cached_context) -- otherwise rebuild and refresh the cache so
        # a later call for this context can reuse it.
        if self._cached_context is context and self._cached_bin_log_probs is not None:
            log_probs = self._cached_bin_log_probs
        else:
            expected_rates = self.expected_rates(context)
            log_probs = self._bin_log_probs(context, expected_rates)
            self._cached_bin_log_probs = log_probs
            self._cached_context = context
        return cast(TensorVar, pt.sum(log_probs))

    def expected_rates(self, context: Context) -> TensorVar:
        r"""Expected Poisson mean of each bin, all modifiers applied.

        This is :math:`\lambda(x)` of
        :class:`~pyhs3.distributions.histfactory.HistFactoryPrediction`, the rate
        that :meth:`log_likelihood` compares the observed counts with.  The
        expression is cached for ``context`` like the likelihood terms, so
        calling this after :meth:`log_likelihood` with the same context reuses
        its subgraph.

        Args:
            context: Mapping of parameter names to PyTensor variables

        Returns:
            PyTensor expression of shape ``(B,)``, ``B`` the total number of
            bins over all axes, when every parameter is a scalar.
        """
        if self._cached_context is context and self._cached_expected_rates is not None:
            return self._cached_expected_rates
        expected_rates = self._compute_expected_rates(context, self._get_total_bins())
        self._cached_expected_rates = expected_rates
        self._cached_bin_log_probs = None
        self._cached_context = context
        return expected_rates

    def log_expression(self, context: Context) -> TensorVar:
        """Log-probability for the channel: the summed Poisson log-pmf.

        Overrides :meth:`Distribution.log_expression` to return
        :meth:`log_likelihood` directly, the sum of per-bin Poisson log-pmfs,
        rather than taking ``log`` of the probability-space
        :meth:`likelihood`. This keeps the result finite where the
        probability-space product would underflow to ``0.0``.

        Args:
            context: Mapping of parameter names to PyTensor variables

        Returns:
            PyTensor expression for the channel log-probability.
        """
        return self.log_likelihood(context)

    def to_hist(self) -> Any:
        """
        Convert HistFactory channel to hist.Hist with categorical process axis.

        Creates a single histogram combining all samples using a categorical axis.
        The first axis is a categorical axis with sample names (labeled "process"),
        followed by the original binning axes. An unnamed sample is labeled as
        :meth:`~pyhs3.distributions.histfactory.samples.Samples.labels` says.

        Returns:
            hist.Hist: Histogram with shape ``(n_samples, *binning_shape)`` where:
                - Axis 0: Categorical axis "process" with sample names
                - Remaining axes: Original binning axes from self.axes
                - Values: Sample contents (with errors as variances)

        Examples:
            >>> channel = HistFactoryDistChannel(
            ...     name="SR",
            ...     axes=[{"name": "mass", "min": 100, "max": 150, "nbins": 5}],
            ...     samples=[
            ...         {"name": "signal", "data": {"contents": [105, 106, 107, 108, 109], "errors": [0.5, 0.6, 0.7, 0.8, 0.9]}},
            ...         {"name": "background", "data": {"contents": [110, 111, 112, 113, 114], "errors": [0.05, 0.06, 0.07, 0.08, 0.09]}}
            ...     ]
            ... )
            >>> h = channel.to_hist()
            >>> h
            Hist(
              StrCategory(['signal', 'background'], name='process'),
              Regular(5, 100, 150, name='mass'),
              storage=Weight()) # Sum: WeightedSum(value=1095, variance=2.5755)
            >>> h.axes[0]
            StrCategory(['signal', 'background'], name='process')
            >>> h["signal", :]  # Get all mass bins for signal sample
            Hist(Regular(5, 100, 150, name='mass'), storage=Weight()) # Sum: WeightedSum(value=535, variance=2.55)
        """
        # First axis: categorical sample axis (use "process" since "sample" is a protected keyword in hist)
        process_axis = hist.axis.StrCategory(self.samples.labels(), name="process")

        # Convert remaining axes to hist.axis objects
        binning_axes = [axis.to_hist() for axis in self.axes]

        # Create histogram with all axes (categorical first, then binning axes)
        h = hist.Hist(process_axis, *binning_axes, storage=hist.storage.Weight())  # ty: ignore[invalid-argument-type]

        # Calculate shape from axes (excluding the sample axis)
        binning_shape = tuple(axis.nbins for axis in self.axes)

        # Fill histogram by iterating over samples
        for i, sample in enumerate(self.samples):
            # Reshape contents and variances for this sample
            contents_nd = np.array(sample.data.contents).reshape(binning_shape)
            variances_nd = np.square(sample.data.errors).reshape(binning_shape)

            # Set values for this sample using integer indexing
            # The sample order matches the categorical axis order, so h[i, ...] corresponds to the sample's label
            stacked = np.stack([contents_nd, variances_nd], axis=-1)
            h[i, ...] = stacked

        return h


def poisson_log_pmf(observed_data: TensorVar, expected_rates: TensorVar) -> TensorVar:
    r"""Per-bin Poisson log-probability of ``observed_data`` given ``expected_rates``.

    Both have the same shape; so does the result,
    :math:`\log P(observed_i \mid expected_i)`.
    """
    # Per-bin Poisson log-probability:
    # log P(observed_i | expected_i) = observed_i * log(expected_i) - expected_i - log(observed_i!)
    #
    # Guard against 0 * log(0) = NaN when observed_i == 0 and expected_i == 0.
    # The Poisson log-pmf for k=0 is just -lambda (since log(0!) = 0), so when
    # observed == 0 we only need -expected_rates; the full expression is only
    # needed (and safe) when observed > 0.  When observed > 0 and expected == 0
    # the result is correctly -inf (P(k>0 | lambda=0) = 0).
    #
    # The log's argument is guarded separately from the switch's output: PyTensor
    # differentiates both branches of a switch, so the untaken `full` branch still
    # contributes a gradient of observed/expected_rates = 0/0 = NaN at this point,
    # and multiplying that NaN by the switch's zero mask does not clear it. Substituting
    # a nonzero placeholder for expected_rates inside the log (only where observed == 0,
    # where `full`'s value and gradient are discarded anyway) keeps both finite.
    # The placeholder is a float64 constant: a bare 1.0 becomes a float32
    # constant, and with one the JAX backend loses double precision in the log
    # of the joint kernel's rates.
    safe_rates = pt.switch(pt.eq(observed_data, 0), np.float64(1.0), expected_rates)
    full = (
        observed_data * pt.log(safe_rates)
        - expected_rates
        - pt.gammaln(observed_data + 1)
    )
    return cast(
        TensorVar,
        pt.switch(pt.eq(observed_data, 0), -expected_rates, full),
    )


def joint_log_likelihood(
    channels: list[HistFactoryDistChannel], context: Context
) -> TensorVar:
    """The summed Poisson log-pmf of every bin of ``channels``, as one term.

    The channels' yields come from one
    :class:`~pyhs3.distributions.histfactory.kernel.HistFactoryKernel`, so the
    graph has the same structure however many channels there are, and each
    operation compiles once rather than once per channel's shape. The result
    equals the sum of the channels' own Poisson terms.
    Each channel must be :meth:`~HistFactoryPrediction.vectorisable` in
    ``context``; a channel listed twice enters twice.
    """
    kernel = HistFactoryKernel()
    for channel in channels:
        channel.add_to_kernel(kernel)
    observed = pt.concatenate(
        [channel.observed_counts(context) for channel in channels]
    )  # (B,)
    return cast(
        TensorVar,
        pt.sum(poisson_log_pmf(observed, kernel.rates(context))),
    )


# Registry of histfactory distributions
distributions: dict[str, type[Distribution]] = {
    "histfactory_dist": HistFactoryDistChannel,
}

# Define what should be exported from this module
__all__ = [
    "HistFactoryDistChannel",
    "HistFactoryPrediction",
    "distributions",
    "joint_log_likelihood",
    "poisson_log_pmf",
]
