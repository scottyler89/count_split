# Release process

## Release readiness checklist

1. Confirm `CHANGELOG.md` and the package version describe the release.
2. Run the local quality gates:

   ```bash
   ruff check .
   python -m pytest
   python -m build
   python -m twine check dist/*
   ```

3. Install the wheel into a clean environment and run an import/allocation
   smoke test.
4. Run the downstream `sc_robust` suite against the built candidate.
5. Verify `git status --short` is empty and inspect the tag target.
6. Create an annotated tag:

   ```bash
   git tag -a v1.0.0 -m "count_split 1.0.0"
   ```

7. Push the reviewed commits and tag explicitly:

   ```bash
   git push origin main
   git push origin v1.0.0
   ```

8. Configure the existing PyPI `count_split` project to trust the GitHub
   publisher `scottyler89/count_split`, workflow `release.yml`, environment
   `pypi`.
9. Create a GitHub Release from the immutable tag. Publishing the release
   builds, validates, and uploads that exact source through short-lived PyPI
   trusted-publishing credentials.
10. Verify the published package metadata, README, license, provenance, and
    SHA-256 digests.

Do not reuse a version or move a published release tag. If a candidate changes
after tagging, delete only the unpublished local tag, make a new commit, and
recreate it at the reviewed commit.
