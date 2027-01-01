.. diataxis: explanation
.. status: implemented

How pyhs3 Builds a Model
==========================

.. mermaid::
   :config: {"theme": "forest", "darkMode": "true"}

   flowchart TD
       A["HS3 dict / JSON"] --> B["Workspace<br/>(validated data)"]
       B --> C["Dependency graph<br/>(parameters → functions → distributions)"]
       C --> D["Topological sort"]
       D --> E["PyTensor graph construction<br/>(graph built, not yet compiled)"]
       E --> F["First model.pdf / .logpdf call"]
       F --> G["Compiled function<br/>(cached for reuse)"]

A workspace holds validated data. It does not know how to evaluate
anything. Building a model is the process that turns that data into
something you can call. This page walks through the stages in the diagram
above: the dependency graph, the sort that orders it, the parameters those
nodes create, and what "compiled" actually means and when it happens.

Why a dependency graph
------------------------

A distribution or function can reference another function's output by name,
instead of a raw parameter. A function named ``signal_fraction`` with
expression ``signal_events / total_events`` depends on ``total_events``,
which might itself be a sum of two other names. pyhs3 cannot compile
``signal_fraction`` before it knows what ``total_events`` evaluates to, so it
first builds a graph of every such reference:

.. code-block:: text

   signal_events ─┐
                  ├─▶ total_events ─▶ signal_fraction ─▶ measured_fraction
   background_events ─┘

This is not a graph you construct: pyhs3 builds it by scanning every
distribution and function's declared inputs for names that match another
function's output.

Topological sort: why order matters
--------------------------------------

Once the graph exists, pyhs3 sorts it topologically: every node appears only
after every node it depends on. Compiling ``signal_fraction`` before
``total_events`` exists would leave its formula referencing an undefined
name. The sort is what guarantees that never happens, regardless of the
order distributions and functions were listed in the workspace.

Parameter discovery and bounds
---------------------------------

Any name that appears in a distribution or function but is never itself the
output of a function is a leaf of the graph — a parameter. pyhs3 creates one
for every leaf the model uses, and you do not have to list each in
``parameter_points``, but something the model is built from must define it:
the parameter point the model uses, an axis of its domain, a data axis, or
the variate of a distribution. The model rejects a name that nothing defines
and names every field that refers to it, since such a name is most often a
misspelt reference, and as a free parameter it would have no starting value
and no range. A **free** parameter becomes a plain graph input, and
the graph evaluates it at whatever value you pass, inside or outside its
domain. The ``min``/``max`` of a ``domains`` entry are bounds for the
minimizer, not part of the graph: :meth:`~pyhs3.Model.compile_nll` returns
them as ``nll.bounds`` for you to pass to SciPy or iminuit (see
:doc:`/howto/minimize_nll`). An axis that omits ``min`` or ``max`` leaves the
parameter unbounded on that side, ``-inf`` or ``inf`` in ``nll.bounds``. A
parameter marked ``const=True`` in ``parameter_points`` is baked into the
graph as a constant at its literal value instead; an out-of-domain constant
is used as-is, with a warning. A fixed axis of the domain,
``{"name": "p", "value": 0}``, bakes the parameter in the same way at that
value, and a parameter point that gives it a different value is rejected.

Keeping bounds out of the graph keeps the graph smaller, and it means the
gradient you get outside a bound is the likelihood's own gradient. If you
hand ``model.log_prob`` to a minimizer yourself, that minimizer is
responsible for keeping each parameter inside its domain.

This is also why a workspace whose domain lists a parameter needs no
``parameter_points`` entry for it: a parameter only has to be defined once,
by any of the sources above.

Resolving a reference by name only works because a name means one thing.
HS3 puts the names of distributions, functions, data, likelihoods, domains,
parameter points and parameters in one `global namespace
<https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/1_introduction.md>`_,
so :class:`~pyhs3.Workspace` rejects a document that defines a name twice,
including a domain axis that lists a parameter under the name of a function.
Analyses are outside that namespace: an analysis can share its likelihood's
name. The names an expression can refer to (parameters, variables,
functions and distributions) must also be identifiers that the expression
grammar does not reserve, see :func:`~pyhs3.identifiers.check_identifier`.

Observables and vectorization
--------------------------------

A parameter that is one of a likelihood's data axes is treated differently
from an ordinary free parameter: pyhs3 creates it as a 1D vector rather than
a scalar, so a model built from a likelihood can be evaluated against every
event or bin at once instead of one at a time. The mechanics of vector
parameters — how to opt an ordinary parameter into the same treatment, and
what changes about evaluation once you do — are covered in
:doc:`/explanation/broadcasting`, not here.

Why the joint likelihood is exposed in log space
----------------------------------------------------

Building a model from an :class:`~pyhs3.analyses.Analysis` or a
:class:`~pyhs3.likelihoods.Likelihood` exposes ``model.log_prob``: the joint
log-probability of exactly the terms the likelihood lists (one for each
distribution paired with data, one for each auxiliary distribution), summed
once in log space rather than multiplied in probability space and logged
afterward. Per-distribution evaluation follows the same logic:
:doc:`/howto/evaluate_model`'s ``logpdf``/``logpdf_unsafe`` evaluate
directly in log space rather than computing ``log(pdf(...))`` afterward.

The reason in both cases is the same: for a multi-channel likelihood built
from many per-bin or per-channel probability factors (a HistFactory model is
the common case), the probability-space product can underflow to exactly
zero in floating point well before the log of that product would. Summing
log-probabilities avoids the underflow rather than working around it after
the fact. This is also why ``model.log_prob`` is what gets passed to
:func:`pyhs3.jaxify` for gradient-based minimization, instead of jaxifying a
probability-space ``pdf`` and taking a log of the result.

See :doc:`/explanation/normalization` for how pyhs3 normalizes a distribution over its
observable domain, a separate concern from the log-space summation
described here.

What "compiled" means for a distribution
--------------------------------------------

A distribution's graph is built (topologically sorted, tensors created) as
soon as the model is constructed, but not compiled into an executable
function until first use. ``pdf``/``pdf_unsafe`` and ``logpdf``/
``logpdf_unsafe`` compile and cache separate functions on first call, one
per distribution per path. :meth:`~pyhs3.Model.graph_summary` reports
``Compiled: Yes``/``No`` from the ``pdf`` path's cache only — calling only
``logpdf`` for a distribution compiles and caches its log-space function
without ``graph_summary`` reflecting that. Building the graph is cheap and
happens for every distribution up front; compiling is the expensive step
PyTensor performs once per distribution per path, under whichever ``mode``
the model was constructed with.
