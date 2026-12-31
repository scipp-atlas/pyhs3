.. diataxis: reference
.. status: implemented

Python API
==========

Top-Level
---------

.. currentmodule:: pyhs3

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   Workspace
   Model
   jaxify
   JaxifiedGraph
   from_hifa
   to_hifa
   hifa_modifier_settings
   metadata.Metadata
   metadata.PackageInfo

Modules
-------

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   compiled
   distributions
   distributions.batching
   functions
   axes
   domains
   parameter_points
   parameter_context
   data
   likelihoods
   analyses
   generic_parse
   identifiers
   exceptions
   normalization
   tensorutils
   transpile

Base Classes
------------

.. currentmodule:: pyhs3

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   base.Evaluable
   base.ResolutionModel
   base.DecayType
   collections.HS3Item
   collections.OptionallyNamedModel
   collections.NamedModel
   collections.NamedCollection
   context.Context

Compiled Likelihoods
--------------------

.. currentmodule:: pyhs3.compiled

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   compile_nll
   default_nll_mode
   llvm_nll_mode
   nll_cxxflags
   CompiledNLL
   BatchedCompiledNLL

Functions
---------

.. currentmodule:: pyhs3.functions

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   Functions
   Function
   BatchableFunction
   ProductFunction
   SumFunction
   GenericFunction
   InterpolationFunction
   PolynomialFunction
   HistFactoryFunction
   DerivativeFunction
   IntegralFunction
   RooRecursiveFractionFunction
   GaussModelFunction
   TruthModelFunction

Distributions
-------------

.. currentmodule:: pyhs3.distributions

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   Distributions
   Distribution
   BatchableDistribution
   SampleableDistribution
   LogProbTerms
   GaussianDist
   NormalDist
   UniformDist
   PoissonDist
   PoissonContinuousDist
   ExponentialDist
   LogNormalDist
   GenNormalDist
   LandauDist
   MultivariateNormalDist
   MixtureDist
   MixtureModel
   ProductDist
   EfficiencyProductDist
   DensityFunctionDist
   LogDensityFunctionDist
   RateExtendedDist
   RateDensityDist
   CombinedDist
   composite.CombinedDistComponent
   ArrayDist
   composite.ArrayDistComponent
   BinCountsDistribution
   BinCountsExtendedDist
   BinCountsDensityDist
   GenericDist
   PolynomialDist
   ChebychevDist
   BernsteinPolyDist
   CrystalBallDist
   AsymmetricCrystalBallDist
   ArgusDist
   BukinDist
   RelativisticBreitWignerDist
   physics.RelativisticBreitWignerChannel
   DecayDist
   HistFactoryDistChannel

HistFactory
-----------

.. currentmodule:: pyhs3.distributions.histfactory

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   HistFactoryPrediction
   joint_log_likelihood
   poisson_log_pmf
   samples.Sample
   samples.Samples
   data.SampleData
   modifiers.Modifier
   modifiers.ModifierData
   modifiers.ParameterModifier
   modifiers.InterpolatedModifier
   modifiers.ParametersModifier
   modifiers.NormFactorModifier
   modifiers.NormSysModifier
   modifiers.HistoSysModifier
   modifiers.ShapeFactorModifier
   modifiers.StatErrorModifier
   modifiers.CustomModifier
   modifiers.NormSysData
   modifiers.HistoSysData
   modifiers.HistoSysDataContents
   modifiers.Modifiers
   interpolations.Interpolation
   kernel.HistFactoryKernel
   kernel.ChannelKernel

CMS
---

Functions and distributions whose HS3 ``type`` carries the ``CMS::`` prefix,
as written by CMS Combine.

.. currentmodule:: pyhs3.functions

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   CMSAsymPowFunction
   ProcessNormalizationFunction

.. currentmodule:: pyhs3.distributions

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   FastVerticalInterpHistPdf2Dist
   FastVerticalInterpHistPdf2D2Dist
   GGZZBackgroundDist
   QQZZBackgroundDist

Axes
----

.. currentmodule:: pyhs3.axes

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   Axis
   BoundedAxis
   ContinuousAxis
   UnbinnedAxis
   CategoricalAxis
   FixedAxis
   RegularAxis
   IrregularAxis
   DomainCoordinateAxis
   BinnedAxis
   UnbinnedDataAxis
   BinnedDataAxis
   BinnedAxes
   DomainAxes
   DomainAxis

Domains
-------

.. currentmodule:: pyhs3.domains

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   Domains
   Domain
   ProductDomain

Parameter Points
----------------

.. currentmodule:: pyhs3.parameter_points

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   ParameterPoints
   ParameterSet
   ParameterPoint

Parameter Context
-----------------

.. currentmodule:: pyhs3.parameter_context

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   ParameterContext

Data
----

.. currentmodule:: pyhs3.data

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   Data
   Datum
   PointData
   UnbinnedData
   BinnedData
   CombinedData
   CombinedDataComponent
   check_selection_keys
   GaussianUncertainty

Parsing
-------

.. currentmodule:: pyhs3.generic_parse

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   parse_expression
   sympy_to_pytensor
   analyze_sympy_expr
   GenericExpressionMixin
   RESERVED_NAMES

Identifiers
-----------

.. currentmodule:: pyhs3.identifiers

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   check_identifier

Likelihoods
-----------

.. currentmodule:: pyhs3.likelihoods

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   Likelihoods
   Likelihood

Analyses
--------

.. currentmodule:: pyhs3.analyses

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   Analyses
   Analysis

Exceptions
----------

.. currentmodule:: pyhs3.exceptions

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   HS3Exception
   ExpressionParseError
   ExpressionEvaluationError
   WorkspaceValidationError
   UnlistedParameterError
   AnalysisParameterError
   MissingInitialValueError
   UnknownParameterOfInterestError
   DuplicateEntityError
   custom_error_msg
   named_validation_error
   object_label
   object_path

Utilities
---------

.. currentmodule:: pyhs3

.. autosummary::
   :toctree: _generated/
   :nosignatures:

    normalization.bound_tensors
    normalization.gauss_legendre_bin_integrals
    normalization.gauss_legendre_integral
    normalization.gauss_legendre_log_integral
    normalization.multidimensional_normalization_error
    normalization.require_finite_bounds
    normalization.substitute_variable
    tensorutils.ensure_array
    tensorutils.is_scalar_multiplicative_identity
    tensorutils.merge_duplicate_nodes

Typing
------

.. currentmodule:: pyhs3.typing.aliases

.. autosummary::
   :toctree: _generated/
   :nosignatures:

    EntityType
    TensorVar
