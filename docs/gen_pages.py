"""Builds the docs site's pages from the repo's own Markdown, so nothing is written twice.

Run by mkdocs-gen-files at build time (mkdocs.yml); the pages exist only in the site:
- README.md, split at its "## " headings into one page per section (the intro is the home page);
- docs/model_card.md and the reports in results/ (with their images);
- SUMMARY.md, the navigation (mkdocs-literate-nav).
Links are rewritten for the site: to a page if the target is one, otherwise to the file on
GitHub (code, configs). `mkdocs build --strict` fails on any link left broken.
"""
import posixpath
import re
from pathlib import Path

import mkdocs_gen_files
from mkdocs.structure.files import InclusionLevel

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/haamidr/learned-drone-dynamics"
LINK = re.compile(r"(!?\[[^\]]*\])\(([^)\s]+)\)")

# README sections by heading, grouped for the navigation (sections not listed go in "More")
GROUPS = {
    "Getting started": ["Setup", "Usage"],
    "Models": ["Data", "Model and training", "Evaluation", "Reproducing all experiments",
               "Pipeline: DVC"],
    "Control": ["Control: model-predictive control with the learned models",
                "External benchmark: safe-control-gym",
                "External benchmark in 3D: safe-control-gym 3D quadrotor"],
    "Operations": ["Serving: `/predict` API", "Ensemble and uncertainty",
                   "Drift detection and automatic retraining", "Live monitoring of API traffic",
                   "Dashboards and alerts: Prometheus, Alertmanager and Grafana",
                   "Continuous integration"],
    "Reference": ["Layout", "Docs site"],
}
REPORTS = {  # results/<file>: navigation title
    "experiments.md": "Prediction experiments", "mpc.md": "MPC on this repo's simulator",
    "uncertainty.md": "Ensemble uncertainty", "safe_control_gym.md": "safe-control-gym benchmark",
    "safe_control_gym_3d.md": "safe-control-gym benchmark, 3D",
}


def slug(title):
    return re.sub(r"[^a-z0-9]+", "-", title.lower().replace("`", "")).strip("-")


def split_readme(text):
    """(title, body) per "## " section, outside code fences; the intro first as (None, ...)."""
    sections, title, lines, fence = [], None, [], False
    for line in text.splitlines():
        if line.startswith("```"):
            fence = not fence
        if not fence and line.startswith("## "):
            sections.append((title, lines))
            title, lines = line[3:].strip(), []
        else:
            lines.append(line)
    sections.append((title, lines))
    return [(t, "\n".join(ls).strip() + "\n") for t, ls in sections]


def rewrite(text, src, page, pages):
    """Rewrite the links in `text` (from repo file `src`) for the site page `page`."""
    def fix(m):
        label, target = m.groups()
        if src + target in pages:  # a README section anchor: the README is split into pages
            return f"{label}({posixpath.relpath(pages[src + target], posixpath.dirname(page) or '.')})"
        if re.match(r"[a-z]+:|#|/", target):
            return m.group(0)
        path, _, anchor = target.partition("#")
        repo_path = posixpath.normpath(posixpath.join(posixpath.dirname(src), path))
        if repo_path in pages:
            new = posixpath.relpath(pages[repo_path], posixpath.dirname(page) or ".")
        else:
            kind = "tree" if (ROOT / repo_path).is_dir() else "blob"
            new = f"{REPO}/{kind}/main/{repo_path}"
        return f"{label}({new}{'#' + anchor if anchor else ''})"
    return LINK.sub(fix, text)


def build():
    readme = split_readme((ROOT / "README.md").read_text(encoding="utf-8"))
    pages = {"README.md": "index.md", "docs/model_card.md": "model_card.md"}
    pages |= {f"results/{f}": f"results/{f}" for f in REPORTS}
    for img in sorted((ROOT / "results").glob("*.png")) + sorted((ROOT / "results").glob("*.gif")):
        pages[f"results/{img.name}"] = f"results/{img.name}"
        with mkdocs_gen_files.open(f"results/{img.name}", "wb") as f:
            f.write(img.read_bytes())

    # GitHub's heading anchors are the same slugs as the page names
    pages |= {f"README.md#{slug(t)}": f"{slug(t)}.md" for t, _ in readme if t is not None}
    section_pages = {}
    for title, body in readme:
        page = "index.md" if title is None else f"{slug(title)}.md"
        heading = "" if title is None else f"# {title}\n\n"
        with mkdocs_gen_files.open(page, "w") as f:
            f.write(heading + rewrite(body, "README.md", page, pages))
        if title is not None:
            section_pages[title] = page
    for src, page in pages.items():
        if src.endswith(".md") and src != "README.md":
            text = (ROOT / src).read_text(encoding="utf-8")
            with mkdocs_gen_files.open(page, "w") as f:
                f.write(rewrite(text, src, page, pages))

    listed = {t for ts in GROUPS.values() for t in ts}
    nav = ["* [Home](index.md)"]
    for group, titles in GROUPS.items():
        nav.append(f"* {group}")
        nav += [f"    * [{t.replace('`', '')}]({section_pages[t]})" for t in titles if t in section_pages]
        if group == "Reference":
            nav.append("    * [Model card](model_card.md)")
    more = [t for t in section_pages if t not in listed]
    if more:
        nav.append("* More")
        nav += [f"    * [{t.replace('`', '')}]({section_pages[t]})" for t in more]
    nav.append("* Results")
    nav += [f"    * [{name}](results/{f})" for f, name in REPORTS.items()]
    with mkdocs_gen_files.open("SUMMARY.md", "w") as f:
        f.write("\n".join(nav) + "\n")
    # literate-nav reads it, but it is not a page of the site (nor in the search index)
    summary = mkdocs_gen_files.FilesEditor.current().files.get_file_from_path("SUMMARY.md")
    summary.inclusion = InclusionLevel.EXCLUDED


build()
