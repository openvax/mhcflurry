---
orphan: true
---

# MHCflurry documentation

To generate Sphinx documentation, from this directory run:

```shell
pip install -r requirements.txt  # first build only
make generate html
```

The build writes HTML to `_build/html`. Pull requests build and test the docs.
On `master`, the [Documentation workflow](https://github.com/openvax/mhcflurry/actions/workflows/docs.yml)
adds `previous-versions/` from the `gh-pages` branch and deploys the combined
artifact to GitHub Pages. If the live site is stale, check the `publish` job.
After deployment, verify the version in the [live guide](https://openvax.github.io/mhcflurry/)
and open the changed page.

To test example code:

```shell
make doctest
```

See `_build/doctest` for detailed output.

For a strict build, use `make generate html doctest SPHINXOPTS="-W --keep-going"`.
The API page includes generated reStructuredText inside an `eval-rst` block;
the three subpackage wrapper pages do the same using native RST includes.
Do not change the API include to a plain Markdown include: the build can then
silently omit the actual class and method documentation. The `api_coverage`
extension fails builds that omit any class in `mhcflurry.__all__` or a
method the guides link to.

The shared percentile guide also has executable Python examples and CLI
templates checked by `test/test_percentile_documentation.py`. Keep its
equations, defaults, and compatibility guidance aligned with the predictor
docstrings and command help when changing calibration behavior.
