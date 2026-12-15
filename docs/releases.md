# Releases

Each release has an immutable version tag. The movable `latest` tag points to the most recent stable release.
The [install instructions](../README.md#install) use the archive of `latest`.
A version tag identifies a specific revision. For long-lived locks, prefer the release wheel and its SHA-256 digest.
GitHub can [recompress source archives](https://docs.github.com/en/repositories/working-with-files/using-files/downloading-source-code-archives) without changing their source files.

## Publish a version

1. Confirm that [release immutability](https://docs.github.com/en/code-security/concepts/supply-chain-security/immutable-releases) is enabled in the [repository settings](https://github.com/itesoro/plira/settings). Set an unused version in `pyproject.toml`. Prefix that version with `v` for the tag.
2. Select the successful [CI run](https://github.com/itesoro/plira/actions/workflows/tests.yml) for the intended commit. CI builds a wheel from the source distribution and tests the installed wheel on Python 3.10 and 3.14.
3. Download the `distributions` artifact. [Draft a release](https://github.com/itesoro/plira/releases/new) against the tested commit, attach the wheel and source distribution, and include release notes.
4. Verify the commit, tag and both file digests. Publish the release and confirm that GitHub marks it as immutable.
5. For a stable release only, move the lightweight tag `latest` to the same commit as the version tag. Never publish a GitHub release named `latest`.

## Verify the installation

For a prerelease, install from its version tag and verify the installed version. Leave `latest` unchanged.
The following steps apply to stable releases.

If publishing succeeded but tagging failed, keep the published version.
Check the version tag against the tested commit, then point `latest` to that commit after verifying it is still the latest stable release.

Check the two commit IDs with `git ls-remote --tags origin`.
For an annotated version tag, compare its peeled commit (the line ending in `^{}`) with `latest`.
In a clean uv project, run the [README installation command](../README.md#install), then check the installed version.

```sh
uv sync --locked
uv run --locked python -c "import plira; from importlib.metadata import version; print(version('plira'))"
```

Repeat with the version tag in place of `latest`.
Both installations should report the version shown on the [latest release](https://github.com/itesoro/plira/releases/latest).
