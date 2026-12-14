# Publish a GitHub release

Distribute the wheel tested by CI as a GitHub release asset.
This lets users pin a version without a package index or a local Git checkout.
GitHub can [recompress source archives](https://docs.github.com/en/repositories/working-with-files/using-files/downloading-source-code-archives) even when the source files stay the same, which can invalidate a lockfile hash.

## Before the first release

In [repository settings](https://github.com/itesoro/plira/settings), under **Releases**, select **Enable release immutability**.
[GitHub locks the tag and assets](https://docs.github.com/en/code-security/concepts/supply-chain-security/immutable-releases) when you publish a release.
The setting applies only to future releases.

## Publish a version

1. Set an unused version in `pyproject.toml`. For version `0.4.0`, use the tag `v0.4.0`.
2. Find the successful [CI run](https://github.com/itesoro/plira/actions/workflows/tests.yml) for the intended commit on `master`. Copy the full commit SHA. CI builds the wheel from the source distribution and tests the installed wheel on Python 3.10 and 3.14.
3. Download and unpack the `distributions` artifact from that run.
4. [Draft a release](https://github.com/itesoro/plira/releases/new) targeting the tested commit. Create the matching tag, add release notes and attach the `.whl` and `.tar.gz` files from the artifact.
5. Verify the commit, tag and filenames before publishing. Check that GitHub marks the published release as immutable. Use a new version for any correction.

## Verify the installation

In a fresh uv project, use the published wheel URL. For example, after publishing `v0.4.0`, run

```sh
uv add --raw 'plira @ https://github.com/itesoro/plira/releases/download/v0.4.0/plira-0.4.0-py3-none-any.whl'
uv run --locked python -c "from importlib.metadata import version; import plira as pla; print(version('plira'))"
```

Check that the version matches the tag and that the SHA-256 hash in `uv.lock` matches the wheel from CI.
Update the README installation examples to use the verified URL.
