# Releasing

Pushing a `vX.Y.Z` tag runs [`release.yml`](../.github/workflows/release.yml), which
builds the package, tests the built wheel and publishes to PyPI with trusted
publishing, so there is no token to store. Once the upload succeeds, it also creates a
draft GitHub release with the sdist and wheel attached.

PyPI files cannot be replaced. If a release is wrong, fix it and release a new version.

## One-time setup

1. In the GitHub repository settings, create an environment named `pypi`, optionally
   with a required reviewer.
2. On PyPI, add a [pending trusted publisher](https://pypi.org/manage/account/publishing/)
   with:

   | Field | Value |
   | --- | --- |
   | Project name | `mosaic-inset-mapper` |
   | Owner | `chrishavlin` |
   | Repository name | `mosaic-inset-mapper` |
   | Workflow name | `release.yml` |
   | Environment name | `pypi` |

   A pending publisher does not reserve the name; the first upload does.

## Releasing a version

1. Run the Release workflow by hand from the Actions tab and check that `build` and
   `test` pass. A manual run never publishes.
2. Set the version and merge the change to `main`:

   ```shell
   uv version X.Y.Z  # also updates uv.lock
   ```

   For the first release the version is already `0.1.0`.
3. Before the first release, also replace the "not on PyPI yet" instructions in the
   README with `pip install mosaic-inset-mapper`, and merge that before tagging.
4. Tag the merge commit and push the tag:

   ```shell
   git tag vX.Y.Z <merge-commit>
   git push origin vX.Y.Z
   ```

5. Check the [PyPI page](https://pypi.org/project/mosaic-inset-mapper/), then install the
   release in a clean environment:

   ```shell
   uv run --isolated --no-project --with mosaic-inset-mapper==X.Y.Z mosaic-inset-mapper --help
   ```
6. Open the draft release for the tag on the
   [Releases page](https://github.com/chrishavlin/mosaic-inset-mapper/releases), edit
   the generated notes if needed, and publish it. The notes list the merged PRs since
   the previous tag; PRs by bot accounts are left out through
   [`.github/release.yml`](../.github/release.yml).

If the job is re-run after a draft exists, `gh release create` fails. Delete the draft
and re-run, or add the files by hand with `gh release upload --clobber`.
