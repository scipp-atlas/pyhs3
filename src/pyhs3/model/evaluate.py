"""
Evaluation of the distributions of a model with compiled PyTensor functions.

:class:`DistributionEvaluator` is the base class of :class:`~pyhs3.Model`
that compiles one function per distribution, on first use, and evaluates
it: :meth:`~pyhs3.Model.pdf`, :meth:`~pyhs3.Model.logpdf`, their
``_unsafe`` variants, :meth:`~pyhs3.Model.pars` and
:meth:`~pyhs3.Model.parsort`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import cast

import numpy as np
import numpy.typing as npt
from pytensor.compile.maker import function
from pytensor.graph.traversal import explicit_graph_inputs

from pyhs3.tensorutils import ensure_array
from pyhs3.typing.aliases import TensorVar


class DistributionEvaluator(ABC):
    """Compile and evaluate the probability density of each distribution of a model.

    A subclass supplies the expressions to compile and the PyTensor mode to
    compile them with; this class compiles each distribution's function
    once, caches it, and checks and orders the arguments of every call.
    """

    def __init__(self) -> None:
        """Start with no compiled functions."""
        # Compiled-function caches: one per output (probability-space vs
        # log-space), since each compiles a different expression down to its
        # own Callable.  But the two expressions differ only by the trailing
        # pt.exp() wrapper (self.distributions[name] is always
        # pt.exp(self.log_distributions[name])), so their free inputs are
        # identical by construction -- _compiled_inputs/_compiled_input_names
        # are therefore a single cache shared by both compile paths (see
        # _compile_expression), populated by whichever of pdf()/logpdf()/
        # pars() compiles first.
        self._compiled_functions: dict[str, Callable[..., npt.NDArray[np.float64]]] = {}
        self._compiled_log_functions: dict[
            str, Callable[..., npt.NDArray[np.float64]]
        ] = {}
        self._compiled_inputs: dict[str, list[TensorVar]] = {}
        # Ordered input names cached alongside _compiled_inputs so that pars()
        # and _reorder_params() avoid rebuilding the list on every pdf/logpdf call.
        self._compiled_input_names: dict[str, list[str]] = {}

    @abstractmethod
    def _distribution_expression(self, name: str) -> TensorVar:
        """The probability-space expression of the distribution ``name``.

        It must be ``pt.exp`` of :meth:`_log_distribution_expression`, so
        that both share their free inputs (see :meth:`_compile_expression`).

        Raises:
            KeyError: If there is no distribution ``name``.
        """

    @abstractmethod
    def _log_distribution_expression(self, name: str) -> TensorVar:
        """The log-space expression of the distribution ``name``.

        Raises:
            KeyError: If there is no distribution ``name``.
        """

    @abstractmethod
    def _compilation_mode(self) -> str:
        """The PyTensor mode to compile the functions with."""

    def _compile_expression(
        self,
        name: str,
        expression: TensorVar,
        compiled_functions: dict[str, Callable[..., npt.NDArray[np.float64]]],
        fn_name: str,
    ) -> Callable[..., npt.NDArray[np.float64]]:
        """
        Get or create a compiled PyTensor function for a single expression.

        Shared by :meth:`_get_compiled_function` and
        :meth:`_get_compiled_log_function`, which differ only in which
        expression (probability-space ``self.distributions[name]`` or
        log-space ``self.log_distributions[name]``) they compile and which
        function cache they populate.

        The probability-space expression is always ``pt.exp()`` of the
        log-space one (see :meth:`_build_distribution_node`), so the two
        graphs share identical free inputs by construction.
        ``self._compiled_inputs``/``self._compiled_input_names`` are therefore
        a single cache shared by both compile paths, populated by whichever
        one compiles first; the second path validates (rather than
        recomputes) the ordering against that shared cache.

        Args:
            name (str): Key into ``compiled_functions`` and the shared input caches.
            expression: The distribution expression to compile.
            compiled_functions: Cache of compiled functions to read and populate
                (``self._compiled_functions`` or ``self._compiled_log_functions``).
            fn_name (str): Name to give the compiled PyTensor function.

        Returns:
            Callable: Compiled PyTensor function.

        Raises:
            RuntimeError: If this expression's free inputs do not match the
                already-cached ordering from the other compile path -- this
                would violate the pt.exp()-derivation invariant above.
        """
        if name not in compiled_functions:
            inputs = [
                var
                for var in explicit_graph_inputs([expression])
                if var.name is not None
            ]
            input_names = [var.name for var in inputs if var.name is not None]

            if name in self._compiled_input_names:
                cached_names = self._compiled_input_names[name]
                if input_names != cached_names:
                    msg = (
                        f"pdf/logpdf input mismatch for distribution '{name}': "
                        f"{input_names} vs already-cached {cached_names}. "
                        "The probability- and log-space expressions are expected "
                        "to share identical free inputs by construction."
                    )
                    raise RuntimeError(msg)
            else:
                # Cache the inputs list (and their names) for consistent ordering
                # so pars() and _reorder_params() don't rebuild the name list per
                # evaluation, and so the other compile path can validate against it.
                self._compiled_inputs[name] = cast(list[TensorVar], inputs)
                self._compiled_input_names[name] = input_names

            compiled_functions[name] = cast(
                Callable[..., npt.NDArray[np.float64]],
                function(
                    inputs=inputs,
                    outputs=expression,
                    mode=self._compilation_mode(),
                    on_unused_input="ignore",
                    name=fn_name,
                    trust_input=True,
                ),
            )
        return compiled_functions[name]

    def _get_compiled_function(
        self, name: str
    ) -> Callable[..., npt.NDArray[np.float64]]:
        """
        Get or create a compiled PyTensor function for the specified distribution.

        The distribution expression already includes both the main likelihood
        and extended likelihood terms, so no additional combination is needed.

        Args:
            name (str): Name of the distribution.

        Returns:
            Callable: Compiled PyTensor function.
        """
        return self._compile_expression(
            name,
            self._distribution_expression(name),
            self._compiled_functions,
            name,
        )

    def _get_compiled_log_function(
        self, name: str
    ) -> Callable[..., npt.NDArray[np.float64]]:
        """
        Get or create a compiled PyTensor function for a distribution's log-PDF.

        Mirrors :meth:`_get_compiled_function` but compiles the log-space
        expression (``self.log_distributions[name]``) instead of the
        probability-space one.  Evaluating in log space keeps
        ``log(prod(exp(...)))`` collapsed so it does not underflow to ``-inf``
        for HistFactory channels with many bins or large expected counts.

        Args:
            name (str): Name of the distribution.

        Returns:
            Callable: Compiled PyTensor function returning the log-PDF.
        """
        return self._compile_expression(
            name,
            self._log_distribution_expression(name),
            self._compiled_log_functions,
            f"log_{name}",
        )

    def pdf_unsafe(
        self,
        name: str,
        **parametervalues: float | list[float] | npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """
        Evaluates the PDF with automatic type conversion (convenience method).

        This method automatically converts parameter values to numpy arrays before
        evaluation and, unlike :meth:`pdf`, does not check that each array has
        the dimensionality of its compiled input.  An array passed for a scalar
        parameter is then not rejected: the default C backend reads only its
        first element.  Use this for convenience in testing or interactive use.

        Args:
            name (str): Name of the distribution to evaluate.
            **parametervalues: Values for each parameter (floats, lists, or arrays).

        Returns:
            npt.NDArray[np.float64]: The evaluated PDF value.

        See Also:
            :meth:`pdf`: Type-safe version requiring numpy arrays
            :meth:`logpdf_unsafe`: Log PDF with automatic type conversion

        Example:
            >>> model.pdf_unsafe("gauss", x=1.5, mu=0.0, sigma=1.0)  # floats ok, also for a vector input  # doctest: +SKIP
            >>> model.pdf_unsafe("gauss", x=[1.5], mu=0.0, sigma=1.0)  # lists ok  # doctest: +SKIP
        """
        # Convert all parameter values to numpy arrays
        converted_params = {
            key: ensure_array(value) for key, value in parametervalues.items()
        }
        func = self._get_compiled_function(name)
        return func(
            *self._promote_inputs(name, self._reorder_params(name, converted_params))
        )

    def pdf(
        self, name: str, **parametervalues: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        Evaluates the probability density function of the specified distribution.

        This method requires all parameter values to be numpy arrays with dtype float64.
        For automatic type conversion, use :meth:`pdf_unsafe` instead.

        Args:
            name (str): Name of the distribution to evaluate.
            **parametervalues: Values for each parameter as numpy arrays.

        Returns:
            npt.NDArray[np.float64]: The evaluated PDF value.

        Raises:
            TypeError: If any parameter value is not a numpy array of the
                compiled input's dtype (float64).
            ValueError: If an array's dimensionality differs from its
                compiled input's (e.g. a vector passed for a scalar parameter).

        See Also:
            :meth:`pdf_unsafe`: Convenience version with automatic type conversion
            :meth:`logpdf`: Log PDF with strict type checking

        Example:
            >>> import numpy as np
            >>> model.pdf("gauss", x=np.array(1.5), mu=np.array(0.0), sigma=np.array(1.0))  # doctest: +SKIP
        """
        # Use compiled function for better performance
        func = self._get_compiled_function(name)
        positional_values = self._reorder_params(name, parametervalues)
        self._check_inputs(name, positional_values)
        return func(*positional_values)

    def logpdf_unsafe(
        self,
        name: str,
        **parametervalues: float | list[float] | npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """
        Evaluates the log PDF with automatic type conversion (convenience method).

        This method automatically converts parameter values to numpy arrays before
        evaluation and, unlike :meth:`logpdf`, does not check that each array
        has the dimensionality of its compiled input.  An array passed for a
        scalar parameter is then not rejected: the default C backend reads only
        its first element.  Use this for convenience in testing or interactive
        use.

        Args:
            name (str): Name of the distribution to evaluate.
            **parametervalues: Values for each parameter (floats, lists, or arrays).

        Returns:
            npt.NDArray[np.float64]: The log of the PDF.

        See Also:
            :meth:`logpdf`: Type-safe version requiring numpy arrays
            :meth:`pdf_unsafe`: PDF with automatic type conversion

        Example:
            >>> model.logpdf_unsafe("gauss", x=1.5, mu=0.0, sigma=1.0)  # floats ok  # doctest: +SKIP
        """
        # Convert all parameter values to numpy arrays
        converted_params = {
            key: ensure_array(value) for key, value in parametervalues.items()
        }
        func = self._get_compiled_log_function(name)
        return func(
            *self._promote_inputs(name, self._reorder_params(name, converted_params))
        )

    def logpdf(
        self, name: str, **parametervalues: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        Evaluates the natural logarithm of the PDF.

        This method requires all parameter values to be numpy arrays with dtype float64.
        For automatic type conversion, use :meth:`logpdf_unsafe` instead.

        The logarithm is evaluated in log space via a compiled log-PDF function
        (``log(prod(exp(...)))`` stays collapsed), so the result remains finite
        for HistFactory channels where the probability-space ``pdf`` underflows
        to ``0.0``.

        Args:
            name (str): Name of the distribution to evaluate.
            **parametervalues: Values for each parameter as numpy arrays.

        Returns:
            npt.NDArray[np.float64]: The log of the PDF.

        Raises:
            TypeError: If any parameter value is not a numpy array of the
                compiled input's dtype (float64).
            ValueError: If an array's dimensionality differs from its
                compiled input's (e.g. a vector passed for a scalar parameter).

        See Also:
            :meth:`logpdf_unsafe`: Convenience version with automatic type conversion
            :meth:`pdf`: PDF with strict type checking

        Example:
            >>> import numpy as np
            >>> model.logpdf("gauss", x=np.array(1.5), mu=np.array(0.0), sigma=np.array(1.0))  # doctest: +SKIP
        """
        func = self._get_compiled_log_function(name)
        positional_values = self._reorder_params(name, parametervalues)
        self._check_inputs(name, positional_values)
        return func(*positional_values)

    def pars(self, name: str) -> list[str]:
        """
        Get the ordered list of input parameter names for a distribution.

        This method returns the parameter names in the exact order expected
        by the compiled PDF function. Since the probability- and log-space
        expressions for a distribution share identical free inputs by
        construction (:meth:`pdf` evaluates ``pt.exp()`` of exactly what
        :meth:`logpdf` evaluates), this same ordering is valid for both
        :meth:`pdf` and :meth:`logpdf`.

        Args:
            name: Distribution name

        Returns:
            List of parameter names in the order expected by pdf() and logpdf()

        Example:
            >>> model.pars("model_singlechannel") # doctest: +SKIP
            ['uncorr_bkguncrt_1', 'uncorr_bkguncrt_0', 'model_singlechannel_observed', 'mu', 'Lumi']
        """
        if name not in self._compiled_input_names:
            # Trigger compilation to populate the shared cache.
            self._get_compiled_function(name)
        return self._compiled_input_names[name]

    def parsort(self, name: str, names: list[str]) -> list[int]:
        """
        Similar to numpy's argsort, returns the indices that would sort the parameters.

        Args:
            name: Distribution name
            names: Parameter names to sort

        Returns:
            List of indices that would sort the parameters

        Example:
            >>> model.parsort("model_singlechannel", ["mu", "Lumi", "uncorr_bkguncrt_0", "uncorr_bkguncrt_1", "model_singlechannel_observed"]) # doctest: +SKIP
            [3, 2, 4, 0, 1]

        """
        return [names.index(par) for par in self.pars(name)]

    def _check_inputs(self, name: str, values: Sequence[object]) -> None:
        """Raise if an argument is not an array of its compiled input's dtype and ndim.

        The compiled functions skip PyTensor's input validation
        (``trust_input=True``): the C backend reads only the first element of
        an array passed for a scalar input instead of raising, and rejects
        other types with messages that do not name the parameter.

        Args:
            name: Distribution name; its function must already be compiled.
            values: Parameter values in the order of :meth:`pars`.

        Raises:
            TypeError: If an argument is not a numpy array of the input's dtype.
            ValueError: If an array's dimensionality differs from the input's.
        """
        for var, value in zip(self._compiled_inputs[name], values, strict=True):
            if not isinstance(value, np.ndarray) or value.dtype != var.dtype:
                got = (
                    f"{value.dtype} array"
                    if isinstance(value, np.ndarray)
                    else type(value).__name__
                )
                msg = (
                    f"Parameter '{var.name}' of '{name}' expects a numpy array of "
                    f"dtype {var.dtype}, got {got}; use np.asarray(value, "
                    f"dtype=np.{var.dtype}) or the _unsafe variant."
                )
                raise TypeError(msg)
            if value.ndim != var.ndim:
                msg = (
                    f"Parameter '{var.name}' of '{name}' expects a "
                    f"{var.ndim}-dimensional array, got shape {value.shape}."
                )
                raise ValueError(msg)

    def _promote_inputs(
        self, name: str, values: Sequence[npt.NDArray[np.float64]]
    ) -> list[npt.NDArray[np.float64]]:
        """Give each array at least the dimensionality of its compiled input.

        The compiled functions skip PyTensor's input validation
        (``trust_input=True``), and the C backend reads an array with fewer
        dimensions than its input past the end of its buffer, which can crash
        the interpreter (e.g. a float for a vector observable). Leading
        length-1 axes are added, so a value of shape ``s`` for a ``k``-dimensional
        input becomes shape ``(1,) * (k - len(s)) + s``; a float for a vector
        input becomes shape ``(1,)``. Arrays with as many or more dimensions are
        passed unchanged.

        Args:
            name: Distribution name; its function must already be compiled.
            values: Parameter values in the order of :meth:`pars`.

        Returns:
            The values, each with at least its input's number of dimensions.
        """
        return [
            value.reshape((1,) * (var.ndim - value.ndim) + value.shape)
            if value.ndim < var.ndim
            else value
            for var, value in zip(self._compiled_inputs[name], values, strict=True)
        ]

    def _reorder_params(
        self,
        name: str,
        params: Mapping[str, npt.NDArray[np.float64]],
    ) -> list[npt.NDArray[np.float64]]:
        """
        Reorder parameters to match the expected input order for a distribution.

        Used by both :meth:`pdf` and :meth:`logpdf`: :meth:`pars` returns the
        same ordering for either compiled function.

        Args:
            name: Distribution name
            params: Dictionary of parameter values (numpy arrays)

        Returns:
            List of values in the correct order for the compiled function
        """
        input_order = self.pars(name)
        return [params[param_name] for param_name in input_order]
