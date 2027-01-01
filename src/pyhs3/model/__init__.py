"""
The :class:`Model`: the PyTensor graph of an HS3 model and its evaluation.

The package splits the class's work by stage: :mod:`pyhs3.model.graph` builds
the graph, :mod:`pyhs3.model.log_prob` the joint log-probability of a
likelihood, :mod:`pyhs3.model.generate` its expected and toy data, and
:mod:`pyhs3.model.summary` the summaries of a built model.
"""

from __future__ import annotations

from pyhs3.model.core import Model

__all__ = ["Model"]
