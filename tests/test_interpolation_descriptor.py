"""
Unit tests for the HS3 v0.3 interpolation descriptor.

The descriptor ``{type, in, out}`` is defined in the HistFactory chapter of
the HS3 v0.3 standard:
https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.3_histfactory.md

The reference responses below transcribe the six worked examples of that
chapter, independently of pyhs3's interpolation helpers.
"""

from __future__ import annotations

import numpy as np
import pytensor.tensor as pt
import pytest
from pydantic import ValidationError
from pytensor import function

from pyhs3.distributions.histfactory.interpolations import Interpolation


def _spec_i1(theta, lo, nom, hi):
    """Additive, piecewise linear: ``{"type": "add", "in": "poly1", "out": null}``."""
    return theta * (hi - nom) if theta >= 0 else theta * (nom - lo)


def _spec_i2(theta, lo, nom, hi):
    """Multiplicative, piecewise exponential: ``{"type": "mult", "in": "exp", "out": null}``."""
    return (hi / nom) ** theta if theta >= 0 else (lo / nom) ** (-theta)


def _spec_i3(theta, lo, nom, hi):
    """Additive, quadratic in, linear out: ``{"type": "add", "in": "poly2", "out": "poly1"}``."""
    s = 0.5 * (hi + lo) - nom
    d = 0.5 * (hi - lo)
    if theta > 1:
        return (2 * s + d) * (theta - 1) + hi - nom
    if theta < -1:
        return -(2 * s - d) * (theta + 1) + lo - nom
    return s * theta**2 + d * theta


def _spec_i4(theta, lo, nom, hi):
    """Additive, poly6 in, linear out: ``{"type": "add", "in": "poly6", "out": "poly1"}``."""
    if theta >= 1:
        return theta * (hi - nom)
    if theta <= -1:
        return theta * (nom - lo)
    s = 0.5 * (hi - lo)
    a = (hi + lo - 2 * nom) / 16.0
    return theta * (s + theta * a * (15 + theta**2 * (3 * theta**2 - 10)))


def _spec_i5(theta, lo, nom, hi):
    """Multiplicative, poly6 in, exponential out: ``{"type": "mult", "in": "poly6", "out": "exp"}``."""
    u, v = hi / nom, lo / nom
    if theta >= 1:
        return u**theta
    if theta <= -1:
        return v ** (-theta)
    log_u, log_v = np.log(u), np.log(v)
    s0, a0 = 0.5 * (u + v), 0.5 * (u - v)
    s1, a1 = 0.5 * (u * log_u - v * log_v), 0.5 * (u * log_u + v * log_v)
    s2, a2 = 0.5 * (u * log_u**2 + v * log_v**2), 0.5 * (u * log_u**2 - v * log_v**2)
    a = (15 * a0 - 7 * s1 + a2) / 8
    b = (-24 + 24 * s0 - 9 * a1 + s2) / 8
    c = (-5 * a0 + 5 * s1 - a2) / 4
    d = (12 - 12 * s0 + 7 * a1 - s2) / 4
    e = (3 * a0 - 3 * s1 + a2) / 8
    f = (-8 + 8 * s0 - 5 * a1 + s2) / 8
    return 1 + theta * (
        a + theta * (b + theta * (c + theta * (d + theta * (e + theta * f))))
    )


def _spec_i6(theta, lo, nom, hi):
    """Multiplicative, poly6 in, linear out: ``{"type": "mult", "in": "poly6", "out": "poly1"}``."""
    return 1 + _spec_i4(theta, lo / nom, 1.0, hi / nom)


SPEC_EXAMPLES = [
    pytest.param({"type": "add", "in": "poly1", "out": None}, _spec_i1, id="I1"),
    pytest.param({"type": "mult", "in": "exp", "out": None}, _spec_i2, id="I2"),
    pytest.param({"type": "add", "in": "poly2", "out": "poly1"}, _spec_i3, id="I3"),
    pytest.param({"type": "add", "in": "poly6", "out": "poly1"}, _spec_i4, id="I4"),
    pytest.param({"type": "mult", "in": "poly6", "out": "exp"}, _spec_i5, id="I5"),
    pytest.param({"type": "mult", "in": "poly6", "out": "poly1"}, _spec_i6, id="I6"),
]

THETAS = [-2.5, -1.0, -0.6, -0.1, 0.0, 0.3, 0.9, 1.0, 1.7]


class TestInterpolationParsing:
    """Parsing and serializing the descriptor."""

    def test_parses_in_keyword(self):
        """``in`` is a Python keyword, so the descriptor reads it by alias."""
        interpolation = Interpolation.model_validate(
            {"type": "mult", "in": "poly6", "out": "exp"}
        )
        assert interpolation.type == "mult"
        assert interpolation.in_ == "poly6"
        assert interpolation.out == "exp"

    def test_round_trips_with_null_out(self):
        """Serialization writes ``in`` and keeps an explicit ``out: null``."""
        document = {"type": "add", "in": "poly1", "out": None}
        assert Interpolation.model_validate(document).model_dump() == document

    def test_writes_null_out_when_excluding_none(self):
        """``out`` is a required component, so ``exclude_none`` keeps a null one."""
        document = {"type": "mult", "in": "exp", "out": None}
        interpolation = Interpolation.model_validate(document)
        assert interpolation.model_dump(exclude_none=True) == document
        assert interpolation.model_dump(mode="json", exclude_none=True) == document

    def test_is_hashable(self):
        """Equal descriptors hash equally, so they can group entries."""
        first = Interpolation.model_validate(
            {"type": "add", "in": "poly1", "out": None}
        )
        second = Interpolation.model_validate(
            {"type": "add", "in": "poly1", "out": None}
        )
        assert first == second
        assert len({first, second}) == 1

    @pytest.mark.parametrize(
        "document",
        [
            pytest.param({"type": "add", "in": "poly1"}, id="missing-out"),
            pytest.param({"in": "poly1", "out": None}, id="missing-type"),
            pytest.param({"type": "add", "out": None}, id="missing-in"),
            pytest.param({"type": "sum", "in": "poly1", "out": None}, id="bad-type"),
            pytest.param({"type": "add", "in": "poly3", "out": None}, id="bad-in"),
            pytest.param({"type": "add", "in": "poly1", "out": "log"}, id="bad-out"),
            pytest.param(
                {"type": "add", "in": "poly1", "out": None, "code": 0}, id="extra-key"
            ),
        ],
    )
    def test_rejects_malformed(self, document):
        """Missing, unknown or misspelled components are validation errors."""
        with pytest.raises(ValidationError):
            Interpolation.model_validate(document)


class TestInterpolationCombinations:
    """Combinations the spec leaves undefined, and ones pyhs3 does not compute."""

    @pytest.mark.parametrize(
        ("document", "reason"),
        [
            pytest.param(
                {"type": "add", "in": "poly1", "out": "poly6"},
                "poly6 as out",
                id="out-poly6",
            ),
            pytest.param(
                {"type": "mult", "in": "poly6", "out": "poly6"},
                "poly6 as out",
                id="poly6-poly6",
            ),
            pytest.param(
                {"type": "add", "in": "exp", "out": None},
                "exponential cannot pass through I\\(0\\)=0",
                id="add-exp-in",
            ),
            pytest.param(
                {"type": "add", "in": "exp", "out": "poly1"},
                "exponential cannot pass through I\\(0\\)=0",
                id="add-exp-in-poly1-out",
            ),
            pytest.param(
                {"type": "add", "in": "poly6", "out": "exp"},
                "exponential cannot pass through I\\(0\\)=0",
                id="add-poly6-exp",
            ),
            pytest.param(
                {"type": "mult", "in": "poly6", "out": None},
                "parameters left free",
                id="poly6-null",
            ),
            pytest.param(
                {"type": "add", "in": "poly6", "out": "poly2"},
                "parameters left free",
                id="poly6-poly2",
            ),
        ],
    )
    def test_undefined_combination_is_invalid(self, document, reason):
        """A combination the spec's rule leaves undefined makes the document invalid."""
        with pytest.raises(ValidationError, match=f"not defined by HS3.*{reason}"):
            Interpolation.model_validate(document)

    @pytest.mark.parametrize(
        "document",
        [
            pytest.param(
                {"type": "add", "in": "poly1", "out": "poly1"}, id="add-lin-lin"
            ),
            pytest.param(
                {"type": "add", "in": "poly2", "out": None}, id="add-poly2-null"
            ),
            pytest.param({"type": "mult", "in": "poly1", "out": None}, id="mult-lin"),
            pytest.param(
                {"type": "mult", "in": "exp", "out": "poly1"}, id="mult-exp-lin"
            ),
            pytest.param(
                {"type": "mult", "in": "exp", "out": "exp"}, id="mult-exp-exp"
            ),
            pytest.param(
                {"type": "mult", "in": "poly2", "out": "poly1"}, id="mult-poly2"
            ),
        ],
    )
    def test_defined_but_unimplemented_combination(self, document):
        """pyhs3 refuses a valid combination it cannot evaluate, never substitutes one."""
        with pytest.raises(NotImplementedError, match="does not implement"):
            Interpolation.model_validate(document)


class TestInterpolationResponse:
    """``response`` evaluates the spec's anchored response function I."""

    @pytest.mark.parametrize(("document", "reference"), SPEC_EXAMPLES)
    @pytest.mark.parametrize(
        ("lo", "nom", "hi"),
        [
            pytest.param(8.0, 10.0, 13.0, id="asymmetric"),
            pytest.param(0.7, 1.0, 1.25, id="normsys-like"),
            pytest.param(11.0, 10.0, 12.0, id="same-side"),
        ],
    )
    def test_matches_spec_example(self, document, reference, lo, nom, hi):
        """Each worked example of the spec, at |theta| below, at and above 1."""
        interpolation = Interpolation.model_validate(document)
        theta = pt.dscalar("theta")
        response = function(
            [theta],
            interpolation.response(
                theta,
                pt.constant(nom, dtype="float64"),
                pt.constant(hi, dtype="float64"),
                pt.constant(lo, dtype="float64"),
            ),
        )
        for value in THETAS:
            np.testing.assert_allclose(
                response(value), reference(value, lo, nom, hi), rtol=1e-10, atol=1e-12
            )

    @pytest.mark.parametrize(("document", "reference"), SPEC_EXAMPLES)
    def test_anchors(self, document, reference):
        """I(0) and I(+-1) take the anchor values the spec gives for the type."""
        del reference
        interpolation = Interpolation.model_validate(document)
        lo, nom, hi = 8.0, 10.0, 13.0
        theta = pt.dscalar("theta")
        response = function(
            [theta],
            interpolation.response(
                theta,
                pt.constant(nom, dtype="float64"),
                pt.constant(hi, dtype="float64"),
                pt.constant(lo, dtype="float64"),
            ),
        )
        if document["type"] == "add":
            anchors = {0.0: 0.0, 1.0: hi - nom, -1.0: lo - nom}
        else:
            anchors = {0.0: 1.0, 1.0: hi / nom, -1.0: lo / nom}
        for value, expected in anchors.items():
            np.testing.assert_allclose(response(value), expected, rtol=1e-12)

    def test_broadcasts_over_bins(self):
        """A (B,) nominal and variations with a scalar theta give a (B,) response."""
        interpolation = Interpolation.model_validate(
            {"type": "add", "in": "poly6", "out": "poly1"}
        )
        nom = np.array([10.0, 20.0, 5.0])
        hi = np.array([12.0, 21.0, 6.5])
        lo = np.array([9.0, 18.0, 4.0])
        theta = pt.dscalar("theta")
        response = function(
            [theta],
            interpolation.response(
                theta, pt.constant(nom), pt.constant(hi), pt.constant(lo)
            ),
        )
        result = response(0.4)
        assert result.shape == (3,)
        expected = [_spec_i4(0.4, *args) for args in zip(lo, nom, hi, strict=True)]
        np.testing.assert_allclose(result, expected, rtol=1e-12)
