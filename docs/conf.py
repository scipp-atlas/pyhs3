from __future__ import annotations

import importlib.metadata
import pathlib
import types
from typing import Any, TypeAliasType, get_type_hints

from docutils import nodes
from intersphinx_registry import get_intersphinx_mapping
from pydantic import BaseModel, RootModel
from sphinx.application import Sphinx
from sphinx.environment import BuildEnvironment
from sphinx.ext import intersphinx
from sphinx.util.typing import restify

from pyhs3.collections import HS3Item
from pyhs3.metadata import SUPPORTED_HS3_VERSIONS, hs3_version_key

project = "pyhs3"
copyright = "2025, Giordon Stark"
author = "Giordon Stark"
version = release = importlib.metadata.version("pyhs3")

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.coverage",
    "sphinx.ext.doctest",
    "sphinx.ext.githubpages",
    "sphinx.ext.ifconfig",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_autodoc_typehints",
    "sphinx_copybutton",
    "sphinx_issues",
    "sphinxcontrib.mermaid",
    "sphinxcontrib.pydantic",
    "sphinxcontrib.bibtex",
    "sphinxcontrib.doxylink",
    "sphinxcontrib.typer",
    "matplotlib.sphinxext.plot_directive",
]

# GitHub repo
issues_github_path = "scipp-atlas/pyhs3"

# Generate the API documentation when building
autosummary_generate = True

# Members that pyhs3's models only inherit from pydantic (model_validate,
# model_json_schema, the deprecated parse_obj, ...). The class template leaves
# them out: pydantic documents them, and their docstrings reference pydantic
# internals that do not resolve here.
autosummary_context = {
    "pydantic_members": sorted(set(dir(BaseModel)) | set(dir(RootModel))),
}
numpydoc_show_class_members = False

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# The suffix(es) of source filenames.
# You can specify multiple suffix as a list of string:
source_suffix = [".rst", ".md"]
exclude_patterns = [
    "_build",
    "**.ipynb_checkpoints",
    "Thumbs.db",
    ".DS_Store",
    ".env",
    ".venv",
]

html_theme = "furo"
html_logo = "_static/logo.svg"
html_favicon = "_static/logo.svg"

html_theme_options: dict[str, Any] = {
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/scipp-atlas/pyhs3",
            "html": """
                <svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16">
                    <path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"></path>
                </svg>
            """,
            "class": "",
        },
    ],
    "source_repository": "https://github.com/scipp-atlas/pyhs3",
    "source_branch": "main",
    "source_directory": "docs/",
}

myst_enable_extensions = [
    "colon_fence",
]

intersphinx_mapping = get_intersphinx_mapping(
    packages={
        "python",
        "matplotlib",
        "numpy",
        "pydantic",
        "sympy",
    }
)

intersphinx_mapping["pytensor"] = ("https://pytensor.readthedocs.io/en/latest/", None)

# Add HS3 specification documentation
intersphinx_mapping["hs3"] = (
    "https://hep-statistics-serialization-standard.github.io/",
    None,
)

intersphinx_mapping["hist"] = ("http://hist.readthedocs.io/en/latest/", None)

nitpick_ignore = [
    ("py:class", "_io.StringIO"),
    ("py:class", "_io.BytesIO"),
    # The type variable of RootModel.root, which pydantic does not document.
    ("py:class", "pydantic.root_model.RootModelRootType"),
    # The type variable of NamedCollection, whose root type is list[T].
    ("py:obj", "pyhs3.collections.T"),
]

nitpick_ignore_regex = [
    # numpy.typing.ArrayLike expands into these private, undocumented helpers.
    ("py:class", r"numpy\._typing\..*"),
    # The axis aliases (BinnedAxis, UnbinnedDataAxis, BinnedDataAxis,
    # DomainAxis) are Annotated types, and Sphinx renders their metadata (the
    # discriminator and the validator wrapper) wherever an alias appears;
    # neither function is a documented object.
    ("py:class", r"pyhs3\.axes\._axis_discriminator"),
    ("py:class", r"pyhs3\.exceptions\.custom_error_msg\.<locals>\._validator"),
]

# Render a docstring's "Attributes:" section as fields of the class, so that
# the template's autoattribute entries are the only descriptions of each field.
napoleon_use_ivar = True

always_document_param_types = True
autodoc_typehints = "none"


def _format_type_alias(annotation: Any, _config: Any) -> str | None:
    """Render a PEP 695 ``type`` alias by its name, linked to its definition.

    Left to sphinx-autodoc-typehints, an alias such as ``TensorVar`` renders
    as the name of its class, ``TypeAliasType``, which links nowhere.
    """
    if isinstance(annotation, TypeAliasType):
        return f":py:obj:`~{annotation.__module__}.{annotation.__name__}`"
    return None


typehints_formatter = _format_type_alias

# Sphinx cannot pickle the function above into its environment cache, so it
# rereads the whole project on each build; that is the only cost.
suppress_warnings = ["config.cache"]

# Annotations resolve to where a class is defined, but these projects document
# it under the public path it is re-exported from (and NDArray as data, not a
# class): target name -> (documented name, documented object type or None).
_documented_targets = {
    "pytensor.tensor.variable.TensorVariable": ("pytensor.tensor.TensorVariable", None),
    "pytensor.tensor.type.TensorType": ("pytensor.tensor.TensorType", None),
    "numpy.float64": ("numpy.double", None),
    "np.float64": ("numpy.double", None),
    "npt.NDArray": ("numpy.typing.NDArray", "data"),
    "Mode": ("pytensor.compile.mode.Mode", None),
    "pyhs3.transpile.jaxify": ("pyhs3.jaxify", None),
}


def _resolve_documented_target(
    app: Sphinx,
    env: BuildEnvironment,
    node: nodes.Element,
    contnode: nodes.TextElement,
) -> nodes.reference | None:
    documented = _documented_targets.get(node.get("reftarget", ""))
    if documented is None:
        return None
    node["reftarget"], reftype = documented
    if reftype is not None:
        node["reftype"] = reftype
    resolved = env.get_domain("py").resolve_xref(
        env,
        node["refdoc"],
        app.builder,
        node["reftype"],
        node["reftarget"],
        node,
        contnode,
    )
    return resolved or intersphinx.missing_reference(app, env, node, contnode)


def _resolve_pydantic_member(
    app: Sphinx,
    env: BuildEnvironment,
    node: nodes.Element,
    contnode: nodes.TextElement,
) -> nodes.reference | None:
    """Resolve a field or validator link that names the defining module.

    sphinxcontrib-pydantic links each row of a model's field and validator
    tables to ``<defining module>.<Class>.<member>``, but the API reference
    documents the class under its public path (``pyhs3.Workspace``,
    ``pyhs3.functions.GenericFunction``). The link resolves to the one
    documented member that ends in ``<Class>.<member>``.
    """
    target = node.get("reftarget", "")
    if node.get("reftype") != "obj" or not target.startswith("pyhs3."):
        return None
    suffix = ".".join(target.split(".")[-2:])
    py = env.get_domain("py")
    candidates = [name for name in py.objects if name.endswith(f".{suffix}")]
    if len(candidates) != 1:
        return None
    node["reftarget"] = candidates[0]
    return py.resolve_xref(
        env, node["refdoc"], app.builder, "obj", candidates[0], node, contnode
    )


def _readable_root_type(
    _app: Sphinx,
    what: str,
    _name: str,
    obj: Any,
    _options: Any,
    lines: list[str],
) -> None:
    """Render a ``RootModel``'s root type without its ``Annotated`` metadata.

    sphinxcontrib-pydantic writes the root type with the discriminators and
    validator functions that pydantic attaches through ``Annotated``, and those
    functions are private objects that no documentation page describes.
    """
    if what != "class" or not (isinstance(obj, type) and issubclass(obj, RootModel)):
        return
    # get_type_hints drops Annotated metadata at every nesting level.
    hints = get_type_hints(
        types.SimpleNamespace(
            __annotations__={"root": obj.model_fields["root"].annotation}
        )
    )
    for i, line in enumerate(lines):
        if line.startswith("**Root Type:**"):
            lines[i] = f"**Root Type:** {restify(hints['root'], 'smart')}"


def _hs3_notes(
    _app: Sphinx,
    what: str,
    _name: str,
    obj: Any,
    _options: Any,
    lines: list[str],
) -> None:
    """Note the HS3 version that introduced a component type, and its spec section.

    The version note appears only on types newer than the oldest HS3 version
    pyhs3 reads; a document of any supported version may use the others. The
    version comes from the class's ``hs3_since``, the one place it is stored.
    Sphinx's ``versionadded`` stays for pyhs3's own versions.

    The link to the type's section in the HS3 standard comes from
    ``hs3_ref``, a label of the standard's Sphinx inventory. The nitpicky
    build (``-n -W``) fails on a label the inventory lacks, which is how the
    labels are checked.

    Both notes go after the summary paragraph, above the field tables that
    sphinxcontrib-pydantic appends.
    """
    if what != "class" or not (isinstance(obj, type) and issubclass(obj, HS3Item)):
        return
    notes: list[str] = []
    since = obj.hs3_since
    if since is not None and hs3_version_key(since) > hs3_version_key(
        SUPPORTED_HS3_VERSIONS[0]
    ):
        notes += ["", f"Added in HS3 {since}."]
    if obj.hs3_ref is not None:
        notes += ["", f"HS3 spec: :ref:`hs3:{obj.hs3_ref}`"]
    end = lines.index("") if "" in lines else len(lines)
    lines[end:end] = notes


def setup(app: Sphinx) -> None:
    app.connect("missing-reference", _resolve_documented_target)
    app.connect("missing-reference", _resolve_pydantic_member)
    # Connected after sphinxcontrib-pydantic's own handler, so it runs after
    # that handler has written the root type line.
    app.connect("autodoc-process-docstring", _readable_root_type)
    app.connect("autodoc-process-docstring", _hs3_notes)
    # Runs before doxylink's own builder-inited handler (default priority 500).
    app.connect("builder-inited", _drop_stale_doxylink_cache, priority=400)


def _drop_stale_doxylink_cache(app: Sphinx) -> None:
    """Drop doxylink's cached ROOT mapping when the ROOT version changes.

    doxylink caches the parsed tag file in the build environment under the
    role name and rebuilds it only when the tag file is newer than the cache.
    A tag file of another version can be older (switching back to a version
    already on disk, or a file restored from a CI cache), which would keep the
    previous version's mapping behind the new version's URLs.
    """
    env = app.env
    if getattr(env, "pyhs3_root_doxygen_version", None) != _root_doxygen_version:
        cache = getattr(env, "doxylink_cache", None)
        if cache is not None:
            cache.pop("root", None)
        env.pyhs3_root_doxygen_version = _root_doxygen_version


# Napoleon configuration for custom sections
napoleon_custom_sections = [
    ("HS3 Reference", "references_style"),
    ("ROOT Reference", "references_style"),
]

# ROOT Doxygen cross-references. The version is set in
# _scripts/ROOT_DOXYGEN_VERSION; _scripts/fetch_root_tag.py downloads the
# matching tag file.
_root_doxygen_version = (
    (pathlib.Path(__file__).parent / "_scripts" / "ROOT_DOXYGEN_VERSION")
    .read_text(encoding="utf-8")
    .strip()
)

doxylink = {
    "root": (
        str(pathlib.Path(__file__).parent / f"ROOT-{_root_doxygen_version}.tag"),
        f"https://root.cern/doc/{_root_doxygen_version}/",
    ),
}

# sphinx-copybutton configuration
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True
copybutton_here_doc_delimiter = "EOF"

# bibtex configuration
bibtex_bibfiles = [
    "bib/general_citations.bib",
    "bib/preferred.bib",
    "bib/talks.bib",
]
bibtex_default_style = "unsrt"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]

html_css_files = [
    "css/custom.css",
]

# https://github.com/sphinx-contrib/doxylink/issues/72
doxylink_parse_error_ignore_regexes = [
    "^Skipping define RLogger.hxx::",
    "^Skipping function TClingCallFunc.cxx::",
    "^Skipping function TDavixFile.cxx::",
    "^Skipping function TProof.h::",
    "^Skipping function TProofLite.h::",
    "^Skipping function TStringLong.h::",
    "^Skipping function civetweb.c::",
    "^Skipping function entrylistblock_figure1.C::",
    "^Skipping function legend1.C::",
    "^Skipping function legend2.C::",
    "^Skipping function legend3.C::",
    "^Skipping function polyline.C::",
    "^Skipping function rootcling_impl.cxx::",
    "^Skipping function textalign.C::",
    "^Skipping function textangle.C::",
    "^Skipping function PassiveKeyGrab::",
    "^Skipping function QuartzImage::",
    "^Skipping function QuartzPixmap::",
    "^Skipping function QuartzView::",
    "^Skipping function QuartzWindow::",
    "^Skipping function ROOT::",
    "^Skipping function cout_redirect::",
    "^Skipping function CPyCppyy::",
    "^Skipping function ROOTOpenGLView::",
    "^Skipping function RooStats::",
    "^Skipping function THnBase::",
    "^Skipping function THnSparse::",
    "^Skipping function THnSparseT::",
    "^Skipping function TThreadTimer::",
    # members declared through ROOT's deprecation macros
    "R__DEPRECATED",
    # Python signatures of the ML dataloader pythonization
    "^Skipping function Py_ML::",
    "^Skipping function RooAbsDataHelper::CallPartialUpdate",
    "^Skipping function THnT?::",
    "^Skipping function TMVA::Experimental::if",
    "^Skipping function df042_ThreadSafeRNG.hxx::",
]
