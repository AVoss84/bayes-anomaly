# Contributing

Contributions are welcome. For major changes, please open an issue first to discuss what you would like to change.

## Development

```bash
uv sync --group dev
uv run pytest
```

## Documentation

The site is built with MkDocs from `docs/`; pages, navigation and theme are configured in `mkdocs.yml`.

```bash
make docs-serve   # preview at http://127.0.0.1:8001/bayes-anomaly/
make docs-build   # build into ./site (fails on warnings)
```

Every push to `main` publishes the site to <https://avoss84.github.io/bayes-anomaly/> (workflow "Publish documentation", which can also be run manually from the Actions tab).

## Pull request titles

Pull requests are squash-merged, and the title becomes the commit message on `main`. It must follow [Conventional Commits](https://www.conventionalcommits.org/); a check on every pull request enforces this.

| Title | Use for | Release |
|---|---|---|
| `fix: ...` | bug fixes | patch (0.4.0 → 0.4.1) |
| `feat: ...` | new features | minor (0.4.0 → 0.5.0) |
| `feat!: ...` | breaking changes | minor while below 1.0 (0.4.0 → 0.5.0) |
| `docs:`, `chore:`, `ci:`, `test:`, `refactor:`, `style: ...` | everything else | none, not in the changelog |

## Releases

[release-please](https://github.com/googleapis/release-please) keeps a release pull request (`chore(main): release X.Y.Z`) up to date with every change merged to `main`. Merging it bumps the version in `pyproject.toml`, updates `CHANGELOG.md`, tags the release, creates the GitHub Release and publishes the package to PyPI.
