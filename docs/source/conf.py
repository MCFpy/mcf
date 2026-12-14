"""Build the API from the installed release, using the same imports as readers."""
from importlib.metadata import version as installed_version
import re
import mcf

project = "mcf"
release = version = installed_version("mcf")
if release != mcf.__version__ or release != "0.12.0":
    raise RuntimeError(f"Expected mcf 0.12.0, found {release} at {mcf.__file__}")
author = "Michael Lechner"
copyright = "2026, Michael Lechner"
html_title = f"{project} {release} documentation"
extensions = [
    "sphinx.ext.autodoc", "sphinx.ext.autosummary", "sphinx.ext.mathjax",
    "sphinx.ext.napoleon", "sphinx.ext.githubpages", "sphinx.ext.doctest",
    "sphinx_copybutton", "sphinx_design", "myst_parser",
]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
autosummary_generate = True
autoclass_content = "class"
autodoc_typehints = "none"
html_theme = "pydata_sphinx_theme"
html_sidebars = {"**": []}
html_theme_options = {
    "show_toc_level": 3,
    "icon_links": [
        {"name": "GitHub", "url": "https://github.com/MCFpy/mcf",
         "icon": "fa-brands fa-square-github", "type": "fontawesome"},
        {"name": "PyPI", "url": "https://pypi.org/project/mcf/",
         "icon": "fa-brands fa-python", "type": "fontawesome"},
    ],
}

def prepare_docstring(app, what, name, obj, options, lines):
    """Omit internal notes and resolve old short module names in cross-references."""
    visible = []
    hidden = False
    for line in lines:
        if "<NOT-ON-API>" in line:
            hidden = True
        if "</NOT-ON-API>" in line:
            hidden = False
            continue
        if not hidden:
            visible.append(re.sub(
                r"((?::(?:py:)?(?:class|meth|func|attr|mod):`~?|<))"
                r"(?=(?:mcf_main|optpolicy_main|example_data|reporting)\.)",
                r"\1mcf.", line))
    lines[:] = visible

def setup(app):
    app.connect("autodoc-process-docstring", prepare_docstring, priority=100)
