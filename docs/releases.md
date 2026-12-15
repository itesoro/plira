# Publish a GitHub release

Distribute the wheel tested by CI as a GitHub release asset.
This lets users pin a version without a package index or a local Git checkout.
GitHub can [recompress source archives](https://docs.github.com/en/repositories/working-with-files/using-files/downloading-source-code-archives) even when the source files stay the same, which can invalidate a lockfile hash.

## Check the repository settings

In [repository settings](https://github.com/itesoro/plira/settings), under **Releases**, confirm that **Enable release immutability** is selected.
[GitHub locks the tag and assets](https://docs.github.com/en/code-security/concepts/supply-chain-security/immutable-releases) when you publish a release.
The setting applies only to future releases.

## Publish a version

1. Set an unused version in `pyproject.toml`. The tag is `v` followed by that version.
2. Find the successful [CI run](https://github.com/itesoro/plira/actions/workflows/tests.yml) for the intended commit on `master`. Copy the full commit SHA. CI builds the wheel from the source distribution and tests the installed wheel on Python 3.10 and 3.14.
3. Download and unpack the `distributions` artifact. Check that `plira.txt` contains one requirement pointing to the wheel under the intended tag and that the SHA-256 matches the wheel.
4. [Draft a release](https://github.com/itesoro/plira/releases/new) targeting the tested commit. Create the matching tag, add release notes and attach the `.whl`, `.tar.gz` and `plira.txt` files from the artifact.
5. Verify the commit, tag and all three assets before publishing. Check that GitHub marks the release as immutable.
6. When the release becomes the latest stable version, copy the published `plira.txt` to [`latest.txt`](../latest.txt) on `master`. Never point this file at an unpublished wheel.

## Verify the installation

In a fresh uv project, run the [README installation command](../README.md#install).

```sh
uv add --raw -r https://raw.githubusercontent.com/itesoro/plira/master/latest.txt
uv sync --locked
uv run --locked python -c "from importlib.metadata import version; import plira; print(version('plira'))"
```

Check that the version matches the [latest release](https://github.com/itesoro/plira/releases/latest) and that `uv.lock` contains the SHA-256 hash of the wheel from CI.
The dependency in `pyproject.toml` must reference the immutable, versioned wheel.
