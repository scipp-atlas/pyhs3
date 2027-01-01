"""
HS3 Distribution implementations.

Provides classes for handling various probability distributions including
Gaussian, Mixture, Product, Crystal Ball, and Generic distributions.
Includes both standard HS3 distributions and CMS-specific extensions.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field, SerializeAsAny

# Import modules instead of individual classes
from pyhs3.collections import NamedCollection, dispatch_on_type
from pyhs3.distributions import (
    basic,
    bincounts,
    cms,
    combined,
    composite,
    histfactory,
    mathematical,
    mixture,
    physics,
    point_process,
)
from pyhs3.distributions.batching import BatchableDistribution
from pyhs3.distributions.core import (
    Distribution,
    LogProbTerms,
    SampleableDistribution,
)
from pyhs3.exceptions import custom_error_msg

# Export the distribution classes as the public API of pyhs3.distributions
# Basic distributions
GaussianDist = basic.GaussianDist
NormalDist = basic.NormalDist
UniformDist = basic.UniformDist
PoissonDist = basic.PoissonDist
PoissonContinuousDist = basic.PoissonContinuousDist
ExponentialDist = basic.ExponentialDist
LogNormalDist = basic.LogNormalDist
GenNormalDist = basic.GenNormalDist
LandauDist = basic.LandauDist
MultivariateNormalDist = basic.MultivariateNormalDist

# Composite distributions
MixtureDist = mixture.MixtureDist
MixtureModel = mixture.MixtureModel
ProductDist = composite.ProductDist
EfficiencyProductDist = composite.EfficiencyProductDist
DensityFunctionDist = composite.DensityFunctionDist
LogDensityFunctionDist = composite.LogDensityFunctionDist
RateExtendedDist = point_process.RateExtendedDist
RateDensityDist = point_process.RateDensityDist
CombinedDist = combined.CombinedDist
ArrayDist = combined.ArrayDist
BinCountsDistribution = bincounts.BinCountsDistribution
BinCountsExtendedDist = bincounts.BinCountsExtendedDist
BinCountsDensityDist = bincounts.BinCountsDensityDist

# HistFactory distributions
HistFactoryDistChannel = histfactory.HistFactoryDistChannel

# Mathematical distributions
GenericDist = mathematical.GenericDist
PolynomialDist = mathematical.PolynomialDist
ChebychevDist = mathematical.ChebychevDist
BernsteinPolyDist = mathematical.BernsteinPolyDist

# Physics distributions
CrystalBallDist = physics.CrystalBallDist
AsymmetricCrystalBallDist = physics.AsymmetricCrystalBallDist
ArgusDist = physics.ArgusDist
BukinDist = physics.BukinDist
RelativisticBreitWignerDist = physics.RelativisticBreitWignerDist
DecayDist = physics.DecayDist

# CMS-specific distributions
FastVerticalInterpHistPdf2Dist = cms.FastVerticalInterpHistPdf2Dist
GGZZBackgroundDist = cms.GGZZBackgroundDist
QQZZBackgroundDist = cms.QQZZBackgroundDist
FastVerticalInterpHistPdf2D2Dist = cms.FastVerticalInterpHistPdf2D2Dist

# Export all distribution classes
__all__ = [
    "ArgusDist",
    "ArrayDist",
    "AsymmetricCrystalBallDist",
    "BatchableDistribution",
    "BernsteinPolyDist",
    "BinCountsDensityDist",
    "BinCountsDistribution",
    "BinCountsExtendedDist",
    "BukinDist",
    "ChebychevDist",
    "CombinedDist",
    "CrystalBallDist",
    "DecayDist",
    "DensityFunctionDist",
    "Distribution",
    "Distributions",
    "EfficiencyProductDist",
    "ExponentialDist",
    "FastVerticalInterpHistPdf2D2Dist",
    "FastVerticalInterpHistPdf2Dist",
    "GGZZBackgroundDist",
    "GaussianDist",
    "GenNormalDist",
    "GenericDist",
    "HistFactoryDistChannel",
    "LandauDist",
    "LogDensityFunctionDist",
    "LogNormalDist",
    "LogProbTerms",
    "MixtureDist",
    "MixtureModel",
    "MultivariateNormalDist",
    "NormalDist",
    "PoissonContinuousDist",
    "PoissonDist",
    "PolynomialDist",
    "ProductDist",
    "QQZZBackgroundDist",
    "RateDensityDist",
    "RateExtendedDist",
    "RelativisticBreitWignerDist",
    "SampleableDistribution",
    "UniformDist",
    "registered_distributions",
]

# Combine all distribution registries
registered_distributions: dict[str, type[Distribution]] = {
    **basic.distributions,
    **mixture.distributions,
    **composite.distributions,
    **point_process.distributions,
    **combined.distributions,
    **bincounts.distributions,
    **histfactory.distributions,
    **mathematical.distributions,
    **physics.distributions,
    **cms.distributions,
}

# Any registered distribution type, looked up by ``type`` when validated; see
# :func:`~pyhs3.collections.dispatch_on_type`. SerializeAsAny dumps each item
# with its own class's fields rather than only the base class's.
DistributionType = Annotated[
    SerializeAsAny[Distribution],
    dispatch_on_type(Distribution, registered_distributions),
]


class Distributions(NamedCollection[DistributionType]):
    """
    Collection of distributions for a probabilistic model.

    Manages a set of distribution instances, providing dict-like access
    by distribution name. Handles distribution creation from configuration
    dictionaries and maintains a registry of available distribution types.

    HS3 Reference:
        :external+hs3:ref:`distributions <hs3.sec:distributions>`
    """

    _enforce_unique_names: bool = True

    root: Annotated[
        list[DistributionType],
        custom_error_msg(
            {
                "union_tag_invalid": "Unknown distribution type '{tag}' does not match any of the expected distributions: {expected_tags}"
            }
        ),
    ] = Field(default_factory=list)
