"""Sphinx configuration. Build with: sphinx-build -W docs docs/_build/html"""

from importlib.metadata import version as _version
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from docutils import nodes

project = "fem"
author = "FEM contributors"
release = _version("electromagnetics-fem")
version = ".".join(release.split(".")[:2])

extensions = ["sphinx.ext.mathjax", "myst_parser"]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build"]
myst_heading_anchors = 3

html_theme = "alabaster"
html_theme_options = {
    "description": "Finite-element electromagnetics",
    "fixed_sidebar": True,
}


def resolve_source_links(app, doctree, docname):
    """Keep source links usable in both the repository and the built HTML."""
    if app.builder.format != "html":
        return

    source = Path(app.env.doc2path(docname))
    source_root = Path(app.srcdir).resolve()
    repo_root = source_root.parent
    for reference in doctree.findall(nodes.reference):
        link = urlsplit(reference.get("refuri", ""))
        if link.scheme or link.netloc or not link.path or link.path.startswith("/"):
            continue
        target = (source.parent / unquote(link.path)).resolve()
        target_doc = app.env.path2doc(target)
        if target_doc in app.env.found_docs:
            href = app.builder.get_relative_uri(docname, target_doc)
        elif target.is_relative_to(repo_root) and not target.is_relative_to(source_root) and target.is_file():
            repo_path = quote(target.relative_to(repo_root).as_posix())
            href = f"https://github.com/SolverNotConverging/FEM/blob/main/{repo_path}"
        else:
            continue
        reference["refuri"] = urlunsplit(urlsplit(href)._replace(query=link.query, fragment=link.fragment))


def setup(app):
    app.connect("doctree-resolved", resolve_source_links)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
