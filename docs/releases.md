# Publish a GitHub release

PLiRA installs directly from Git. A version such as `0.4.0` in `pyproject.toml` corresponds to the Git tag `v0.4.0`.

## Before the first release

In [repository settings](https://github.com/itesoro/plira/settings), under **Releases**, select **Enable release immutability**.
[GitHub locks the tag and assets](https://docs.github.com/en/code-security/concepts/supply-chain-security/immutable-releases) when you publish a release.
The setting applies only to future releases.

## Publish a version

1. Set an unused version in `pyproject.toml` and update the installation examples to use the matching tag.
2. On [CI](https://github.com/itesoro/plira/actions/workflows/tests.yml), find the successful push to `master` for that version. Copy the full commit SHA. CI builds the wheel from the source distribution and tests the installed wheel on Python 3.10 and 3.14.
3. [Draft a release](https://github.com/itesoro/plira/releases/new). Create the tag at the tested commit, add release notes and verify the tag, target and version before publishing.
4. Publish the release and check that GitHub marks it as immutable. Use a new version for any correction.

## Verify the installation

In a fresh uv project, run the following commands with the published tag.

```sh
uv add --raw 'plira @ git+https://github.com/itesoro/plira.git@v0.4.0'
uv run --locked python -c "from importlib.metadata import version; import plira as pla; print(version('plira'))"
```

Check that the version matches the tag and that the Git source for `plira` in `uv.lock` points to the tested commit.
