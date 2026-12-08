# Releasing QC4C

Development and CI run on the private GitLab instance. GitHub contains reviewed
public releases and accepts public issues and contributions. The private server is
not linked from public package metadata.

## Before the first public release

1. Confirm that the rights holder has authorized Apache-2.0 publication. Check
   the software author and citation details against the release metadata.
2. Review every file in the public snapshot, including examples, tests, validation
   code, generated archives and configuration. Do not copy `AGENTS.md`, `.pconfig`,
   private CI configuration, artwork under `docs/assets/`, Blender source files or
   private Git history into the public repository.
3. Check that the README, changelog, package URLs and version describe the public
   release. The GitHub repository named in `pyproject.toml` must exist by then.
   Confirm that the public README and package archives contain no private artwork.

## Each release

1. Finish development and tests on GitLab. Choose one commit as the release source.
2. Create a candidate tree with `git archive` from that commit. The
   `.gitattributes` export rules remove private CI files and artwork. Inspect the
   archive, then apply it to a separate checkout of the public GitHub repository.
   Review its diff and preserve any accepted public contributions.
3. Run Ruff and the relevant tests. Build into a new empty distribution directory,
   inspect the wheel and source archive, and run `python -m twine check` on those
   two files. Do not mix them with artifacts from earlier versions.
4. Commit the public release state, tag it with `v` plus the package version, and
   create a GitHub release. The tag and `pyproject.toml` version must match.
5. Upload the reviewed distribution files to PyPI. Use credentials managed outside
   the repository. Verify that a clean environment can install and import that
   exact version from PyPI.

GitHub issues and pull requests need to be reviewed in the private development
tree before the next release, so a later snapshot does not discard public fixes.
Releases and package uploads are deliberate actions, never automatic side effects
of a development push.
