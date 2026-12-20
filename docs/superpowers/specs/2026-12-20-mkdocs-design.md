# Replace Sphinx with MkDocs

## Goal

Replace the Sphinx site with an MkDocs Material site that matches the invoice-agent docs setup, keeps an API reference generated from the package, and can be built and previewed locally with Make.

The published URL stays https://avoss84.github.io/bayes-anomaly/.

## Decisions

- Generate the API reference with mkdocstrings. The pages cover `bhad.model.BHAD`, `bhad.explainer.Explainer`, and the public names in `bhad.utils`.
- Turn `src/notebooks/Toy_Example.ipynb` and `src/notebooks/Titanic_Example.ipynb` into Markdown example pages. Leave the notebooks in `src/notebooks/`. The site does not render notebooks, and the build does not need Pandoc or Jupyter.
- Publish on every push to `main`, and on a manual workflow run. Pushes to the `docs` branch no longer publish.
- Put the Markdown sources in `docs/` and `mkdocs.yml` at the repo root. The invoice agent uses `docs/guide` because `docs/ladr/` stays unpublished. This repo has one docs tree.
- Add a root `Makefile` with `docs-build` and `docs-serve`, matching `just docs-build` and `just docs-serve` in the invoice agent.
- Add an Algorithm page that explains the model, the score, and why a score is locally and globally explainable. The explanation follows Vosseler (2022), sections 2.1–2.4 and the BHAD paragraph of section 3.3, which is the published derivation. The 2023 ResearchGate paper is cited as the explainability write-up. Its page returned HTTP 407 here, so the section order is the 2022 paper's order.

## Site configuration

`mkdocs.yml` at the repo root:

- `site_name`: BHAD
- `site_description`: Bayesian Histogram-based Anomaly Detection
- `site_url`: https://avoss84.github.io/bayes-anomaly/
- `repo_name`: bayes-anomaly
- `repo_url`: https://github.com/AVoss84/bayes-anomaly
- `docs_dir`: docs
- `site_dir`: site
- `copyright`: Copyright 2026 Alexander Vosseler

Theme, copied from the invoice agent:

- Material, indigo primary and accent
- Light and dark palette with the same brightness toggle icons and labels
- Features: `navigation.instant`, `navigation.tracking`, `navigation.sections`, `navigation.expand`, `navigation.footer`, `search.suggest`, `search.highlight`, `content.code.copy`
- Logo and favicon: `assets/logo.svg`, which is the current `docs/bhad_logo.svg` moved to `docs/assets/logo.svg`

Markdown extensions, same list as the invoice agent: `pymdownx.highlight` with `anchor_linenums`, `pymdownx.superfences` with the mermaid fence, `pymdownx.tabbed` with `alternate_style`, `admonition`, `pymdownx.details`, `attr_list`, `md_in_html`, and `toc` with `permalink: true`. Add `pymdownx.arithmatex` with `generic: true`, plus the MathJax script the Material docs specify, so the Algorithm page can show formulas. Confirm that script URL against the Material docs when implementing.

Plugins: `search` and `mkdocstrings`. The Python handler options:

- `docstring_style: auto`. Griffe documents `auto` for a package that mixes styles. `BHAD.__init__` uses Google-style `Args` sections, and `Explainer.get_explanation` uses a NumPy-style `Parameters` section. Auto-detection is heuristic, so the built pages are the check that both parameter lists render as structured sections.
- `show_source: false`
- `show_root_heading: true`
- `filters: ["!^_[^_]"]` so names with a single leading underscore stay off the pages, while `__init__` remains available to the class page

`filters` and `docstring_style` are documented mkdocstrings Python-handler options. `inherited_members` is also documented; only the BHAD page turns it on. The BHAD page must show the constructor parameters, including `contamination` and `nbins`. If the handler's default leaves them only on a separate `__init__` heading, set the documented option that merges `__init__` into the class.

`exclude_docs` includes `superpowers/**`, so this spec and later design notes are not part of the published site.

Navigation:

- Home: `index.md`
- Algorithm: `algorithm.md`
- Installation: `installation.md`
- Quick start: `quickstart.md`
- Examples
  - Toy data: `examples/toy.md`
  - Titanic: `examples/titanic.md`
- API reference
  - BHAD: `api/model.md`
  - Explainer: `api/explainer.md`
  - Utilities: `api/utils.md`

## Pages

`docs/index.md` is the landing page. It takes the welcome text from `docs/source/index.rst` and the research blurb that is duplicated in `docs/source/usage.md` and `docs/source/README.md`: the two papers, the PyCon DE & PyData Berlin 2023 talk, and MaxEnt 2023. It links to Algorithm, Quick start, the two examples, and the API reference. There is no separate usage page. The old `usage.md` is that research blurb, not a usage guide.

`docs/algorithm.md` explains the method in the order of Vosseler (2022), *Risks* 10(7):132. It cites that paper for the derivation and Vosseler (2023), the ResearchGate paper, for the explainability discussion. It states the formulas in the package's notation. It does not copy the paper's prose or its equation blocks.

The sections are:

1. **Idea.** BHAD is an unsupervised detector. Each feature is a histogram. The score of one row is an average of how unusual that row's bins are. The average is a sum, so the contribution of each feature can be read off directly. Runtime grows linearly with the number of rows and the number of features.
2. **Histogram model.** A continuous feature is a piecewise-constant density on disjoint bins, following Knuth (2019) as used in section 2.1. A categorical feature uses one bin per observed level.
3. **Priors.** Given the number of bins \(K\), the bin probabilities have a Dirichlet prior. The package uses the Jeffreys setting \(\alpha_k = 1/2\), which is the `alpha` argument of `BHAD` (default \(1/2\)). \(K\) has a truncated geometric prior that puts more weight on fewer bins when \(0 < \gamma < 1\). \(\gamma\) has a uniform prior on \((0, 1)\), so the prior on \(K\) is hierarchical. The package exposes \(\gamma\) as `prior_gamma` (default \(0.9\)).
4. **Bin choice.** \(K\) and \(\gamma\) are chosen by their MAP estimates, as in section 2.3. `nbins=None` asks the package to do that. A caller can pass `nbins` to fix \(K\).
5. **Predictive probability of a bin.** After the bin probabilities are integrated out, the posterior predictive probability of bin \(s\) equals \((\alpha_s + n_s) / \sum_k (\alpha_k + n_k)\), where \(n_s\) is the count in that bin (equation 13). That is the ratio `score_samples` puts inside the logarithm.
6. **Score.** Features are treated as independent. Equation 14 writes the score as the arithmetic mean of the log predictive probabilities, which is the log of their geometric mean. Nelson (2017) is the paper's reference for averaging probabilities by a geometric mean. `score_samples` returns the sum of those log probabilities. Dropping the division by the number of bins does not change which rows are the most anomalous. `decision_function` subtracts the threshold taken from `contamination`. A value at or below zero is an outlier, and `predict` returns `-1` for those rows and `1` for the others.
7. **Explanations.** Because the score is an unweighted sum of per-feature log probabilities, the features that make a row anomalous are the ones whose bins are rare. A local explanation lists the rarest features for that row (`Explainer.get_explanation`, default five). A global explanation ranks features by how often they are among the rare ones (`global_feat_imp`). For a numeric feature the reference shown to the reader is the empirical CDF. For a categorical feature it is the mode of the probability mass function. Section 3.3 of the 2022 paper also describes a supervised surrogate explainer for a whole outlier ensemble. This package does not implement that surrogate. The page says so in one sentence and then stays with the direct BHAD explanation.

The page ends with the two paper links and the PyCon talk.

`docs/installation.md` is the current install page, in Markdown: `uv venv` plus `uv add bhad`, and the venv plus `pip install bhad` alternative.

`docs/quickstart.md` keeps the current three-step story: optional discretization and Bayesian bin selection, then `fit` / `fit_predict`, then global and local explanations. The code sample is the one in `docs/source/introduction.rst`, corrected so it parses and so the import matches the call:

- a comma after `cat_features=cat_cols`
- `from bhad.explainer import Explainer` and `Explainer(...)`, which is what the notebooks do
- `discretize_obj=model._discretizer`, because that is the attribute the notebooks and the current page pass in
- `get_explanation(nof_feat_expl=5, append=False)` and `global_feat_imp`, which `get_explanation` sets on the fitted explainer

`docs/examples/toy.md` follows `Toy_Example.ipynb` in this order, as copy-paste code blocks. The build does not execute them, and the page does not commit plot images:

1. Draw from `bhad.utils.mvt2mixture` with a 1% outlier component and seed 42.
2. Train/test split.
3. The notebook's IsolationForest grid-search comparison, kept as a code block.
4. Fit `BHAD` with `contamination` equal to that outlier rate, then `decision_function` and `predict`.
5. Fit `Explainer` on the training set and show `get_explanation` and `global_feat_imp`.

`docs/examples/titanic.md` follows `Titanic_Example.ipynb` in this order, the same way:

1. Load OpenML `titanic` version 1, drop `body`, `cabin`, `name`, `ticket`, and `boat`, then `dropna`.
2. Train/test split.
3. Fit `BHAD` with numeric and categorical columns inferred from dtypes.
4. Explain the training set (`nof_feat_expl=5`) and read `global_feat_imp`.
5. `predict` on the test set and explain it (`nof_feat_expl=4`).

Each example page links to its notebook on GitHub (`src/notebooks/Toy_Example.ipynb`, `src/notebooks/Titanic_Example.ipynb` on `main`).

API pages are a heading plus one mkdocstrings directive:

- `docs/api/model.md`: `::: bhad.model.BHAD` with `inherited_members: [fit_predict]`, so the scikit-learn `fit_predict` from `OutlierMixin` is on the page and the other scikit-learn routing methods are not. The handler sets `paths: [src]`, `load_external_modules: true`, and `preload_modules: [sklearn.base]` so that base class is loaded. The README already tells readers to call `fit_predict`.
- `docs/api/explainer.md`: `::: bhad.explainer.Explainer`
- `docs/api/utils.md`: `::: bhad.utils`

Public methods that must appear: `BHAD.fit`, `BHAD.score_samples`, `BHAD.decision_function`, `BHAD.predict`, `BHAD.fit_predict`, `Explainer.fit`, `Explainer.get_explanation`, `Discretize`, `onehot_encoder`, and `mvt2mixture`. Names that start with `_` stay hidden, including `BHAD._discretizer` and `Explainer._calculate_references`.

This change does not rewrite package docstrings.

## Local commands

Root `Makefile`, invoked from the repo root the way `just` is:

| Target | Command | Result |
| --- | --- | --- |
| `make` | lists the targets | short help |
| `make docs-build` | `uv run --group docs mkdocs build --strict` | writes `./site` |
| `make docs-serve` | `uv run --group docs mkdocs serve --dev-addr 127.0.0.1:8001` | preview at http://127.0.0.1:8001/bayes-anomaly/ |

`--strict` makes a broken link or a missing API symbol fail the local build the same way it fails in CI. Port 8001 matches the invoice agent.

Delete `docs/Makefile`. Its Sphinx targets go away with Sphinx. Its `lint` target only runs Black on `src/bhad` and is not part of the new Makefile. Black stays in the `dev` group.

## Dependencies

In `pyproject.toml`, remove `sphinx`, `sphinx_rtd_theme`, `myst-parser`, and `nbsphinx` from the `dev` group.

Add a `docs` group, with the same MkDocs pins as the invoice agent plus the API plugin:

- `mkdocs>=1.6.0`
- `mkdocs-material>=9.5`
- `pymdown-extensions>=10.21.2`
- `mkdocstrings[python]>=1.0.8`, the current release that accepts `docstring_style: auto` and `filters`

`uv run --group docs` installs the project, so mkdocstrings can import `bhad`. The docs build does not install the `dev` group.

## Publishing

Replace `.github/workflows/create_docs.yml`:

- Triggers: `push` to `main`, and `workflow_dispatch`.
- Permissions: `contents: write` (required by the existing `peaceiris/actions-gh-pages` deploy).
- Steps: checkout, Python 3.12, install uv, `uv sync --group docs`, `uv run --group docs mkdocs build --strict`, deploy `site/` to the `gh-pages` branch with `peaceiris/actions-gh-pages@v3` and `force_orphan: true`.
- Remove the Pandoc step and the notebook-copy step.

The invoice agent's publish workflow calls a private Nemetschek reusable workflow. This public repo keeps the existing GitHub Pages setup: the `gh-pages` branch remains the Pages source, so the live URL does not change and no repository setting has to move.

## Other file changes

- `README.md`: the Documentation section keeps the Pages link and adds `make docs-serve` for a local preview. The Examples section still names the two notebooks.
- `docs.yml`: rewrite it as the MkDocs build and preview guide (`make docs-build`, `make docs-serve`, the `main` workflow, the Pages URL). Remove the Sphinx and `gh-pages` manual-copy instructions.
- `.gitignore`: `/site` already ignores the MkDocs output. Remove the Sphinx entries `docs/_build/` and `docs/build/`.

## Sphinx is removed completely

Sphinx stays in the tree only until `make docs-build` exits 0. In that same change, after the MkDocs build succeeds, the Sphinx toolchain is deleted. The two builders are not both left in place.

Removed with the files listed below:

- the `dev` dependencies `sphinx`, `sphinx_rtd_theme`, `myst-parser`, and `nbsphinx`
- `docs/source/`, including `conf.py` and the `.rst` sources
- `docs/Makefile` and its `sphinx-build` / `make html` targets
- the Pandoc install and the notebook copy in `.github/workflows/create_docs.yml`
- the Sphinx steps in `docs.yml`
- the `.gitignore` entries `docs/_build/` and `docs/build/`

No Read the Docs config exists in the repo. Nothing new is added to keep Sphinx buildable.

## Files removed

- `docs/source/conf.py`
- `docs/source/index.rst`
- `docs/source/installation.rst`
- `docs/source/introduction.rst`
- `docs/source/usage.md`
- `docs/source/README.md`
- `docs/source/bhad.rst`
- `docs/source/bhad_modules.rst`
- `docs/Makefile`
- `docs/bhad_logo.svg` after the move to `docs/assets/logo.svg`

## Verification

- `make docs-build` exits 0.
- `site/` contains nine content pages: home, algorithm, installation, quick start, both examples, and the three API pages.
- The built Algorithm page contains the words "posterior predictive", "geometric", and "contamination", and it links to both papers.
- The built BHAD page contains `fit`, `predict`, `decision_function`, `fit_predict`, `contamination`, and `nbins`. The Explainer page contains `get_explanation` and its `nof_feat_expl` parameter. The utilities page contains `Discretize`.
- `make docs-serve` answers on http://127.0.0.1:8001/bayes-anomaly/ while it is running.
- A search of the repo, excluding `docs/superpowers/**` and `CHANGELOG.md`, finds no `sphinx`, `nbsphinx`, `myst-parser`, `sphinx_rtd_theme`, or `sphinx-build`. This spec may still name those tools. A historical mention in `CHANGELOG.md` can stay.

## Out of scope

- Rewriting docstrings to NumPy style, or changing the Python API.
- Executing the notebooks or the example code during the docs build.
- Implementing the ensemble surrogate explainer from section 3.3 of Vosseler (2022). The Algorithm page only names it.
- Versioned docs.
- Switching GitHub Pages from the `gh-pages` branch to the artifact-based Pages deploy.
- Deleting `src/notebooks/`.
