.. diataxis: how-to
.. status: implemented

Minimize the NLL with SciPy or iminuit
======================================

You have an analysis in a workspace and want the best-fit parameters, using a
minimizer such as ``scipy.optimize.minimize`` or iminuit.
:meth:`~pyhs3.Model.compile_nll` compiles the negative log-likelihood and its
gradient once, as a function of a single vector of the free parameters, with
every ``const`` parameter baked in and, unless you ask otherwise (see
`Fit other datasets without recompiling`_), the observed data too.

The workspace below has one unbinned Gaussian with a free mean ``mu`` and
width ``sigma``:

.. doctest:: minimize-nll

    >>> import numpy as np
    >>> import pyhs3
    >>> ws = pyhs3.Workspace(
    ...     metadata={"hs3_version": "0.3"},
    ...     distributions=[
    ...         {
    ...             "name": "g",
    ...             "type": "gaussian_dist",
    ...             "x": "x_obs",
    ...             "mean": "mu",
    ...             "sigma": "sigma",
    ...         }
    ...     ],
    ...     domains=[
    ...         {
    ...             "name": "main",
    ...             "type": "product_domain",
    ...             "axes": [
    ...                 {"name": "mu", "min": -5.0, "max": 5.0},
    ...                 {"name": "sigma", "min": 0.1, "max": 10.0},
    ...             ],
    ...         }
    ...     ],
    ...     data=[
    ...         {
    ...             "name": "d",
    ...             "type": "unbinned",
    ...             "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
    ...             "entries": [[0.4], [1.1], [1.9], [2.3], [2.8], [3.6]],
    ...         }
    ...     ],
    ...     likelihoods=[{"name": "L", "distributions": ["g"], "data": ["d"]}],
    ...     analyses=[
    ...         {
    ...             "name": "A",
    ...             "likelihood": "L",
    ...             "parameters_of_interest": ["mu"],
    ...             "domains": ["main"],
    ...             "init": "init",
    ...         }
    ...     ],
    ...     parameter_points=[
    ...         {
    ...             "name": "init",
    ...             "parameters": [
    ...                 {"name": "mu", "value": 1.0},
    ...                 {"name": "sigma", "value": 2.0},
    ...             ],
    ...         }
    ...     ],
    ... )
    >>> model = ws.model("A", progress=False)

Compile the likelihood
----------------------

.. doctest:: minimize-nll

    >>> nll = model.compile_nll()
    >>> sorted(nll.parameter_names)
    ['mu', 'sigma']

Every method of the result takes or returns a 1-D array with one entry per
free parameter, ordered as ``nll.parameter_names``. ``nll.initial`` is the
starting point from the analysis' parameter set and ``nll.bounds`` holds each
parameter's ``(lower, upper)`` domain bounds as floats, ``-inf`` or ``inf`` for
an open side, in the same order. The compiled function does not apply these
bounds, so pass them to your minimizer:

.. doctest:: minimize-nll

    >>> nll.to_dict(nll.initial) == {"mu": 1.0, "sigma": 2.0}
    True
    >>> dict(zip(nll.parameter_names, nll.bounds)) == {"mu": (-5.0, 5.0), "sigma": (0.1, 10.0)}
    True

Convert between a ``{name: value}`` dict and the vector with
``nll.to_vector`` and ``nll.to_dict``. ``nll.value(x)`` returns the NLL;
``nll.value_and_grad(x)`` returns the NLL and its gradient, shape ``(P,)`` for
``P`` free parameters, from one evaluation:

.. doctest:: minimize-nll

    >>> x = nll.to_vector({"mu": 2.0, "sigma": 1.0})
    >>> value, grad = nll.value_and_grad(x)
    >>> grad.shape
    (2,)

``nll.parameters_of_interest`` lists the analysis' parameters of interest that
are free, and ``nll.poi_indices`` their positions in the parameter vector:

.. doctest:: minimize-nll

    >>> nll.parameters_of_interest
    ('mu',)
    >>> nll.parameter_names[nll.poi_indices[0]]
    'mu'

Minimize with SciPy
-------------------

Pass ``value_and_grad`` with ``jac=True`` so that SciPy uses the analytic
gradient instead of finite differences:

.. code-block:: python

    from scipy.optimize import minimize

    result = minimize(
        nll.value_and_grad, nll.initial, jac=True, bounds=nll.bounds, method="L-BFGS-B"
    )
    best_fit = nll.to_dict(result.x)

L-BFGS-B approximates the curvature of the NLL from the last ``maxcor``
gradient differences, 10 by default. A workspace with hundreds of parameters
and strongly correlated normalization factors has more curvature than 10
differences capture, and the fit then stops at one of SciPy's limits on
iterations (``maxiter``) or on NLL evaluations (``maxfun``) without
converging: ``result.status`` is 1 and ``result.message`` names the limit.
Raise ``maxcor``, together with both limits, or minimize with iminuit
instead (see `Minimize with iminuit`_), whose MIGRAD keeps the full
approximate Hessian:

.. doctest:: minimize-nll

    >>> from scipy.optimize import minimize
    >>> result = minimize(
    ...     nll.value_and_grad,
    ...     nll.initial,
    ...     jac=True,
    ...     bounds=nll.bounds,
    ...     method="L-BFGS-B",
    ...     options={"maxcor": 100, "maxiter": 50_000, "maxfun": 100_000},
    ... )
    >>> best_fit = nll.to_dict(result.x)
    >>> int(result.status)
    0

Check the result
----------------

Don't rely on ``result.success`` alone. If a trial step lands where the NLL
is infinite, L-BFGS-B can fall back to its starting point and still report
success. For example, a lower bound of 0 on a HistFactory ``staterror`` or
``shapefactor`` parameter (a gamma) sets that bin's expected yield to 0. After
the fit, check that the NLL is finite and that the gradient is close to zero
for every parameter not at one of the bounds you passed:

.. doctest:: minimize-nll

    >>> from scipy.optimize import minimize
    >>> bounds = nll.bounds
    >>> result = minimize(
    ...     nll.value_and_grad, nll.initial, jac=True, bounds=bounds, method="L-BFGS-B"
    ... )
    >>> lower, upper = np.array(bounds).T  # each (P,)
    >>> inside = (result.x > lower) & (result.x < upper)
    >>> bool(
    ...     np.isfinite(result.fun) and np.allclose(nll.grad(result.x)[inside], 0.0, atol=1e-3)
    ... )
    True

If the check fails because a bound makes the NLL infinite, give the minimizer
a strictly positive lower bound instead of 0, as pyhf does for its gammas, and
repeat the fit and the check with these bounds. The change is harmless for a
parameter whose NLL is finite at 0:

.. code-block:: python

    bounds = [(1e-10 if lo == 0.0 else lo, hi) for lo, hi in nll.bounds]

Minimize with iminuit
---------------------

iminuit asks for the value and the gradient in separate calls.
``nll.value`` and ``nll.grad`` share one cached evaluation per parameter
vector, so each point still costs one evaluation.

Set ``strategy = 0``. iminuit's default strategy 1 also computes numerical
second derivatives during the minimization, which costs many extra NLL
evaluations even when you pass the gradient. Strategy 0 uses the analytic
gradient alone; compute uncertainties afterwards with ``minuit.hesse()`` or
from ``nll.hessian`` (see `Estimate uncertainties from the Hessian`_):

.. code-block:: python

    from iminuit import Minuit

    minuit = Minuit(nll.value, nll.initial, grad=nll.grad, name=nll.parameter_names)
    minuit.limits = nll.bounds
    minuit.errordef = Minuit.LIKELIHOOD
    minuit.strategy = 0
    minuit.migrad()
    best_fit = dict(zip(minuit.parameters, minuit.values))

Estimate uncertainties from the Hessian
---------------------------------------

``nll.hessian(x)`` returns the second derivatives of the NLL at ``x``, shape
``(P, P)`` with rows and columns ordered as ``nll.parameter_names``. At the best
fit, its inverse is the covariance matrix of the fitted parameters, and the
square roots of its diagonal are their uncertainties:

.. doctest:: minimize-nll

    >>> from scipy.optimize import minimize
    >>> result = minimize(
    ...     nll.value_and_grad, nll.initial, jac=True, bounds=nll.bounds, method="L-BFGS-B"
    ... )
    >>> covariance = np.linalg.inv(nll.hessian(result.x))  # (2, 2)
    >>> errors = dict(zip(nll.parameter_names, np.sqrt(np.diag(covariance))))
    >>> {name: round(float(errors[name]), 3) for name in ("mu", "sigma")}
    {'mu': 0.43, 'sigma': 0.304}

``hessian`` uses automatic differentiation or differences of the gradient,
with a default per backend in ``nll.hessian_method``. Pass ``method=`` to
choose the other; :meth:`~pyhs3.compiled.CompiledNLL.hessian` describes what
each costs and when it applies:

.. doctest:: minimize-nll

    >>> nll.hessian_method
    'gradient-differences'
    >>> exact = nll.hessian(result.x, method="autodiff")  # compiled at this call
    >>> bool(np.allclose(nll.hessian(result.x), exact, rtol=1e-6))
    True

``hessian`` takes the same ``data`` argument as ``value`` (see `Fit other
datasets without recompiling`_), and with ``batched=True`` it returns one
``(P, P)`` matrix per row, shape ``(K, P, P)``.
The inverse is a covariance estimate only where the best fit lies inside the
bounds; at a bound, the curvature there does not describe the uncertainty.

Hold parameters fixed
---------------------

For a fit with the parameter of interest held at a value, or a profile
likelihood scan, pass ``fixed`` with the values to hold. Each fixed parameter
is baked into the compiled function like a ``const`` parameter, without
rebuilding the model, and drops out of ``nll.parameter_names``,
``nll.initial`` and ``nll.bounds``. A fixed parameter of interest also drops
out of ``nll.parameters_of_interest``. The scan below profiles ``sigma`` at
three values of ``mu``:

.. doctest:: minimize-nll

    >>> from scipy.optimize import minimize
    >>> profile = {}
    >>> for mu in (1.0, 2.0, 3.0):
    ...     fixed_nll = model.compile_nll(fixed={"mu": mu})
    ...     result = minimize(
    ...         fixed_nll.value_and_grad,
    ...         fixed_nll.initial,
    ...         jac=True,
    ...         bounds=fixed_nll.bounds,
    ...         method="L-BFGS-B",
    ...     )
    ...     profile[mu] = round(float(result.fun), 3)
    ...
    >>> fixed_nll.parameter_names, fixed_nll.parameters_of_interest
    (('sigma',), ())
    >>> profile
    {1.0: 10.803, 2.0: 8.831, 3.0: 10.708}

Each value compiles the likelihood anew. A name that is ``const`` or not a free
parameter of the likelihood raises ``ValueError``.

Fit other datasets without recompiling
--------------------------------------

To fit toys or an Asimov dataset, pass ``data_inputs=True``, which makes the
binned observed counts inputs of the compiled function (the ``data_inputs``
argument of :meth:`~pyhs3.Model.compile_nll` lists which counts, and what
stays baked in). ``value``, ``grad`` and ``value_and_grad`` then take a
``data`` mapping with the same keys and shapes as ``model.observed_data``, one
``(B,)`` array per channel for a channel of ``B`` bins, keyed by channel name.
Without ``data``, they use the model's observed data. The auxiliary data (the
global observables of the constraint terms) also stay baked in unless you pass
``auxdata_inputs=True`` (see `Fit toy datasets`_).

.. doctest:: minimize-nll-data

    >>> import numpy as np
    >>> import pyhs3
    >>> from scipy.optimize import minimize
    >>> ws = pyhs3.from_hifa(
    ...     {
    ...         "channels": [
    ...             {
    ...                 "name": "SR",
    ...                 "samples": [
    ...                     {
    ...                         "name": "signal",
    ...                         "data": [5.0, 10.0],
    ...                         "modifiers": [
    ...                             {"name": "mu", "type": "normfactor", "data": None}
    ...                         ],
    ...                     },
    ...                     {"name": "background", "data": [50.0, 60.0], "modifiers": []},
    ...                 ],
    ...             }
    ...         ],
    ...         "observations": [{"name": "SR", "data": [52.0, 75.0]}],
    ...         "measurements": [{"name": "meas", "config": {"poi": "mu", "parameters": []}}],
    ...         "version": "1.0.0",
    ...     }
    ... )
    >>> model = ws.model("meas", progress=False)
    >>> model.observed_data  # shape (2,): one count per bin of SR
    {'model_SR': array([52., 75.])}
    >>> nll = model.compile_nll(data_inputs=True)
    >>> asimov = {"model_SR": np.array([60.0, 80.0])}  # expected counts at mu = 2
    >>> result = minimize(
    ...     nll.value_and_grad, nll.initial, args=(asimov,), jac=True, bounds=nll.bounds
    ... )
    >>> round(float(result.x[0]), 3)
    2.0

A wrong channel name raises ``KeyError`` and an array of the wrong shape raises
``ValueError``. With ``backend="jax", batched=True``, every row of the batch
uses the same ``data``. Leave ``data_inputs`` off when you fit only the
observed data: the compiled function then folds data-dependent terms such as
``log(n!)`` into constants once, instead of computing them on every call.

Fit toy datasets
----------------

For toys, call ``model.sample_data`` with the number of toys, a seeded
``numpy.random.Generator`` and the parameter values to draw around. It returns
one ``(n, B)`` array of Poisson counts per binned channel, keyed like
``model.observed_data``. Row ``i`` of every channel together is one toy, which
you pass as ``data`` to the likelihood compiled above. The binned channels are
the HistFactory channels and the bin-count distributions; ``sample_data`` draws
every bin of both independently around ``model.expected_data``, as the
Poisson likelihood of each bin implies.

.. doctest:: minimize-nll-data

    >>> toys = model.sample_data(3, rng=np.random.default_rng(0), mu=1.0)
    >>> toys["model_SR"].shape  # (n, B): 3 toys of 2 bins
    (3, 2)
    >>> fits = []
    >>> for i in range(3):
    ...     toy = {name: counts[i] for name, counts in toys.items()}
    ...     result = minimize(
    ...         nll.value_and_grad, nll.initial, args=(toy,), jac=True, bounds=nll.bounds
    ...     )
    ...     fits.append(round(float(result.x[0]), 2))
    ...
    >>> fits
    [0.0, 1.17, 2.15]

These toys randomize only the main measurement. The auxiliary data, the
global observables of the constraint terms, stay at their observed values, so
the toys are conditional on them, and a test statistic distribution built from
them leaves out the fluctuations of the auxiliary measurements.

For full toys, which also draw each global observable from its constraint
distribution at the given parameter values, as pyhf's ``make_pdf(pars).sample``
does, pass ``include_auxdata=True`` to ``model.sample_data``. Compile the
likelihood with ``auxdata_inputs=True`` as well as ``data_inputs=True``, so
that its ``data`` mapping takes the counts and the auxiliary data of a toy
together. The model below adds a ``normsys`` on the background, whose Gaussian
constraint has one global observable:

.. doctest:: minimize-nll-auxdata

    >>> import numpy as np
    >>> import pyhs3
    >>> from scipy.optimize import minimize
    >>> ws = pyhs3.from_hifa(
    ...     {
    ...         "channels": [
    ...             {
    ...                 "name": "SR",
    ...                 "samples": [
    ...                     {
    ...                         "name": "signal",
    ...                         "data": [5.0, 10.0],
    ...                         "modifiers": [
    ...                             {"name": "mu", "type": "normfactor", "data": None}
    ...                         ],
    ...                     },
    ...                     {
    ...                         "name": "background",
    ...                         "data": [50.0, 60.0],
    ...                         "modifiers": [
    ...                             {
    ...                                 "name": "bkg_norm",
    ...                                 "type": "normsys",
    ...                                 "data": {"hi": 1.1, "lo": 0.9},
    ...                             }
    ...                         ],
    ...                     },
    ...                 ],
    ...             }
    ...         ],
    ...         "observations": [{"name": "SR", "data": [52.0, 75.0]}],
    ...         "measurements": [{"name": "meas", "config": {"poi": "mu", "parameters": []}}],
    ...         "version": "1.0.0",
    ...     }
    ... )
    >>> model = ws.model("meas", progress=False)
    >>> model.auxdata  # Gauss(0 | bkg_norm, 1): one scalar global observable
    {'bkg_norm_constraint': array(0.)}
    >>> nll = model.compile_nll(data_inputs=True, auxdata_inputs=True)
    >>> toys = model.sample_data(
    ...     3, rng=np.random.default_rng(0), include_auxdata=True, mu=1.0, bkg_norm=0.0
    ... )
    >>> toys["model_SR"].shape, toys["bkg_norm_constraint"].shape  # (n, B) and (n,)
    ((3, 2), (3,))
    >>> fits = []
    >>> for i in range(3):
    ...     toy = {name: values[i] for name, values in toys.items()}
    ...     result = minimize(
    ...         nll.value_and_grad, nll.initial, args=(toy,), jac=True, bounds=nll.bounds
    ...     )
    ...     fits.append(round(float(result.x[nll.poi_indices[0]]), 2))
    ...
    >>> fits
    [0.05, 1.64, 2.47]

:attr:`~pyhs3.Model.auxdata` lists the global observables with their
observed values, which are the defaults of ``data``.
:meth:`~pyhs3.Model.sample_data` raises ``NotImplementedError``, naming the
term, for a likelihood with a constraint term whose global observable it
cannot draw, instead of leaving that observable fixed.

Reuse the compiled function across sessions
-------------------------------------------

Compiling a large workspace takes minutes. Pass ``cache=True`` to store the
compiled function under ``$XDG_CACHE_HOME/pyhs3`` (``~/.cache/pyhs3``), or a
path to choose the directory. Compiling the same likelihood again with the same
options and the same pyhs3 and PyTensor versions then loads it in seconds;
``nll.from_cache`` tells you which happened. The cached file refers to
PyTensor's compiled C modules, so it is only valid on the machine that wrote
it.

.. doctest:: minimize-nll

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as cache_dir:
    ...     first = model.compile_nll(cache=cache_dir)
    ...     second = model.compile_nll(cache=cache_dir)
    ...
    >>> first.from_cache, second.from_cache
    (False, True)

In your own scripts, ``cache=True`` keeps the files in the default directory
across sessions:

.. code-block:: python

    nll = model.compile_nll(cache=True)

Compile with JAX for large workspaces
-------------------------------------

With the optional JAX dependency installed (``pip install pyhs3[jax]``),
``backend="jax"`` transpiles the likelihood to JAX and compiles it with XLA
instead of PyTensor's C backend. The result is the same ``CompiledNLL``, so the
SciPy and iminuit calls above do not change:

.. code-block:: python

    nll = model.compile_nll(backend="jax", cache=True)

``compile_nll`` returns once XLA has compiled the function, so the first
evaluation is not slower than the others. The backend switches JAX to float64
(``jax_enable_x64``), a process-wide JAX setting, because a likelihood needs
double precision. ``fuse`` and ``mode`` configure the C backend and cannot be
combined with ``backend="jax"``.

With ``cache=True`` the cache stores the exported JAX module, and JAX's
persistent compilation cache in its ``xla`` subdirectory stores the compiled
XLA executable, so a later run skips both the transpilation and the XLA
compile. JAX keeps one compilation cache directory per process: if you set
``jax_compilation_cache_dir`` yourself, ``compile_nll`` keeps your directory.
On large workspaces the JAX backend compiles faster than the C backend and
evaluates the value and gradient several times faster; time both on your own
workspace.

Compile with PyTensor's LLVM backend
------------------------------------

``backend="llvm"`` is opt-in and compiles the likelihood with PyTensor's
experimental LLVM backend (PyTensor's ``"LLVM"`` mode) instead of its C
backend. No PyTensor release includes this backend yet: you need PyTensor
installed from its main branch together with the ``pytensor-llvm`` package
built for it, as PyTensor's LLVM backend documentation describes. Without them,
``compile_nll(backend="llvm")`` raises ``ImportError``.

.. code-block:: python

    nll = model.compile_nll(backend="llvm")

The result is the same ``CompiledNLL``, including its Hessian. The backend
uses :func:`~pyhs3.compiled.llvm_nll_mode`, which keeps PyTensor's
elemwise-fusion rewrites. ``fuse`` and ``mode`` configure the C backend and
cannot be combined with ``backend="llvm"``. Functions compiled with the LLVM
backend cannot be pickled, so ``cache=`` has no effect: each call compiles
anew. PyTensor warns at the first LLVM compile in a process that the backend
is experimental.

Evaluate many parameter points at once
--------------------------------------

For a grid scan, or a minimizer that advances many fits in lockstep, pass
``batched=True`` together with ``backend="jax"``. The methods then take a
``(K, P)`` array, one parameter vector per row with columns ordered as
``nll.parameter_names``, and return one value per row: ``value`` gives shape
``(K,)`` and ``grad`` gives ``(K, P)``. The example below evaluates nine values
of ``mu`` with every other parameter at its initial value:

.. code-block:: python

    nll = model.compile_nll(backend="jax", batched=True, cache=True)
    X = np.tile(nll.initial, (9, 1))  # (9, P): nine copies of the start point
    X[:, nll.parameter_names.index("mu")] = np.linspace(0.0, 4.0, 9)
    values, grads = nll.value_and_grad(X)  # (9,), (9, P)

``nll.initial``, ``nll.bounds``, ``nll.to_vector`` and ``nll.to_dict`` still
describe a single parameter vector; stack vectors as rows to build a batch.
One compiled likelihood accepts any batch size, but XLA compiles it once per
batch size ``K``, at the first call with that ``K``, so keep ``K`` fixed
across calls. With ``cache=True`` that XLA compile is also cached across
sessions. One batched call costs much less than the same number of one-point
calls, and the saving per point grows with the batch size.

Choose the compile mode
-----------------------

By default ``compile_nll`` compiles without PyTensor's elemwise fusion, which
keeps the first compile of a large workspace short. Fused kernels evaluate
faster, so for a long fitting campaign (many fits or a fine profile scan),
pass ``fuse=True``, ideally together with ``cache=True`` so you pay the longer
compile once. On large workspaces, fusion makes the first compile several
times slower and each evaluation faster. Time your own workspace
before choosing.

.. code-block:: python

    nll = model.compile_nll(fuse=True, cache=True)

Pass ``mode=`` with any PyTensor mode, for example ``mode="CVM"``, to replace
the default (see :func:`~pyhs3.compiled.default_nll_mode`); it cannot be
combined with ``fuse=True``. With PyTensor's ``config.linker`` set to
``"auto"`` (the default) or ``"numba"``, ``mode="FAST_RUN"`` compiles with
Numba, which does not finish compiling large workspaces; with ``"cvm"`` it is
the same as ``mode="CVM"``. ``gradient=False`` compiles the value only, for
minimizers that do not use a gradient.

Fix a C compile error with Apple's clang
----------------------------------------

On macOS, PyTensor's C backend uses whichever ``clang++`` it finds:
``pytensor.config.cxx`` shows which one. conda-forge's ``pytensor`` package
installs its own ``clang++``, which an activated conda or pixi environment
provides; otherwise, for example after ``pip install pyhs3``, it is Apple's
``/usr/bin/clang++``. For a large workspace, ``compile_nll`` with Apple's
compiler can stop with:

.. code-block:: text

    fatal error: bracket nesting level exceeded maximum of 256

The gradient of a parameter that many terms depend on sums all their
contributions in one operation, and the C code PyTensor generates for a very
wide sum nests deeper than Apple clang's default limit.
``nll.hessian(x, method="autodiff")`` joins one column per free parameter in
one operation, so with many free parameters its first call can stop with the
same error. Raise the limit before
the first compile, either in the environment:

.. code-block:: bash

    PYTENSOR_FLAGS="gcc__cxxflags=-fbracket-depth=4096" python your_fit.py

or in Python, before calling ``compile_nll``:

.. code-block:: python

    import pytensor

    pytensor.config.gcc__cxxflags = "-fbracket-depth=4096"

Alternatively, run in an activated conda or pixi environment with
conda-forge's ``pytensor``, whose ``clang++`` compiles these workspaces as is,
or use ``backend="jax"``, which does not go through the C compiler.
