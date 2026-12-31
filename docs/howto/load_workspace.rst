.. diataxis: how-to
.. status: implemented

Load a Workspace from an HS3 JSON File
========================================

You have an HS3 workspace as a JSON file — exported from RooFit, HistFactory,
or ``combine``, or written by hand — and need it as a ``pyhs3.Workspace``.

Load the file
--------------

Use ``Workspace.load()``, passing the file's path:

.. doctest::

    >>> import json
    >>> import tempfile
    >>> import pyhs3
    >>> workspace_json = {
    ...     "metadata": {"hs3_version": "0.3"},
    ...     "distributions": [
    ...         {
    ...             "name": "gauss",
    ...             "type": "gaussian_dist",
    ...             "x": "x",
    ...             "mean": "mu",
    ...             "sigma": "sigma",
    ...         }
    ...     ],
    ... }
    >>> import pathlib
    >>> with tempfile.TemporaryDirectory() as tmpdir:
    ...     path = str(pathlib.Path(tmpdir) / "workspace.json")
    ...     with open(path, "w") as f:
    ...         json.dump(workspace_json, f)
    ...     ws = pyhs3.Workspace.load(path)
    ...
    >>> ws.distributions[0].name
    'gauss'

``Workspace.load()`` reads and parses the JSON, then validates it exactly as
``pyhs3.Workspace(**data)`` does. It is a convenience for the common case of
starting from a file instead of an in-memory dictionary.

For the HS3 versions pyhs3 reads, see :class:`~pyhs3.metadata.Metadata`.

Handle a workspace that fails to validate
-------------------------------------------

A file that doesn't match the HS3 schema raises
``pyhs3.exceptions.WorkspaceValidationError`` rather than a raw parsing
error. By default, the error message lists the first 20 problems and
summarizes how many more exist; pass ``verbose=True`` to see every one:

.. doctest::

    >>> import pyhs3
    >>> broken_json = {"distributions": [{"name": "gauss", "type": "gaussian_dist"}]}
    >>> with tempfile.TemporaryDirectory() as tmpdir:
    ...     broken_path = str(pathlib.Path(tmpdir) / "broken.json")
    ...     with open(broken_path, "w") as f:
    ...         json.dump(broken_json, f)
    ...     ws = pyhs3.Workspace.load(
    ...         broken_path, verbose=True, suppress_traceback=False
    ...     )  # doctest: +ELLIPSIS
    ...
    Traceback (most recent call last):
        ...
    pyhs3.exceptions.WorkspaceValidationError: ...

The example above is missing ``metadata`` and the distribution's required
``x``/``mean``/``sigma`` parameters, all of which show up in the validation
error.

.. warning::
    ``suppress_traceback`` defaults to ``True``, which sets
    ``sys.tracebacklimit = 0`` for the rest of the process on a validation
    failure, not just for this call. Pass ``suppress_traceback=False``, as
    above, in a long-running process (a notebook, a service) where you don't
    want a single bad workspace to suppress every later traceback.

Find the entry an error points to
-----------------------------------

Each problem names the objects it comes from, from the top of the document
down: the collection, the object's ``name`` in quotes, and its ``type`` in
parentheses, then the problem after a colon. Search the file for the quoted
name to find the entry:

.. doctest::

    >>> from pydantic import ValidationError
    >>> gauss = {
    ...     "name": "gauss",
    ...     "type": "gaussian_dist",
    ...     "x": "x",
    ...     "mean": "mu",
    ...     "sigma": "sigma",
    ...     "width": 1.0,
    ... }
    >>> try:
    ...     pyhs3.Workspace(metadata={"hs3_version": "0.3"}, distributions=[gauss])
    ... except ValidationError as exc:
    ...     print(exc.errors()[0]["msg"])
    ...
    distributions['gauss'] (gaussian_dist): unknown key 'width'

An object inside another, such as a modifier of a sample of a
``histfactory_dist``, follows its parent after ``>``, as in
``distributions['SR'] (histfactory_dist) > samples['bkg'] > modifiers['alpha']
(normsys): unknown key 'foo'``. A field follows its object after a dot, as in
``distributions['gauss'] (gaussian_dist).sigma``. An object without a name,
such as an unnamed HistFactory sample, is given by its position: ``samples[0]``.
An unnamed modifier also shows the parameters it names, as in
``modifiers[0] (staterror on 'gamma_0', 'gamma_1')``.

An unknown ``type`` lists the types pyhs3 accepts in its place. In code,
``pyhs3.distributions.registered_distributions`` and
``pyhs3.functions.registered_functions`` map every supported ``type`` to its
class:

.. doctest::

    >>> "gaussian_dist" in pyhs3.distributions.registered_distributions
    True

Building a ``pyhs3.Workspace`` from a dictionary raises pydantic's
``ValidationError`` for a schema problem. Each error keeps the type and
``loc`` pydantic gives it, so code that reads ``exc.errors()`` sees the same
locations; only the message names the objects. ``Workspace.load()`` lists
the same messages. The checks that run after the schema, such as a reference
to a name nothing defines, raise ``WorkspaceValidationError`` with each
object named the same way:

.. doctest::

    >>> from pyhs3.exceptions import WorkspaceValidationError
    >>> try:
    ...     pyhs3.Workspace(
    ...         metadata={"hs3_version": "0.3"},
    ...         likelihoods=[{"name": "L", "distributions": ["nope"], "data": [1.0]}],
    ...     )
    ... except WorkspaceValidationError as exc:
    ...     print(exc)
    ...
    Workspace has unresolved references:
      - likelihoods['L']: references unknown distribution 'nope'

Select a domain and parameter set when building the model
-------------------------------------------------------------

A loaded workspace is used the same way as one built from a dictionary. If
the file defines named domains and parameter sets, select them by name:

.. code-block:: python

    ws = pyhs3.Workspace.load("my_analysis.json")
    model = ws.model(domain="signal_region", parameter_set="best_fit")

See :meth:`~pyhs3.Workspace.model` for how it selects a domain and
parameter set for each kind of target you can pass it.
