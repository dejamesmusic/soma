# verified somatic core mirror imports

this tool imports official signed releases, not the local build paths in the
logossoma catalogue. it reuses `verify.py`'s official download helper, pinned
Ed25519 public key, archive normalization and metadata conventions. signature
verification is mandatory, including the separately published signature hash.

## audit (no repository writes)

requires python 3.10+, git, cryptography, a fresh local soma checkout with all
historical tags, and a separate logossoma checkout. review and trust these inputs
before running. install cryptography in a virtual environment outside either
checkout. use the current public main branch and compare local refs with remote
refs (read-only) before preparing a review clone.

```sh
python -m pip install cryptography
# from the soma checkout, once the tool is installed:
git ls-remote --heads --tags origin
python tools/sync_releases.py --catalogue ../logossoma 1.6.2 1.6.3 1.6.4
```

for an uninstalled review copy, use `PYTHONPATH="$PWD/tools" python /path/to/review/tools/sync_releases.py` instead, with the same arguments, while in the soma checkout. the supplied `verify.py` must come from the trusted soma checkout.

checks: catalogue identity, date and filenames; official registry file set and
SHA-256 of every asset; signature over raw release.json bytes; signed runtime,
version, release date, bundle name, size and hash; safe archive members. missing
assets, absent cryptography, unexpected archive layouts or mismatches stop the
operation. the audit makes no tags, commits or changes to either input checkout.

## prepare locally only, after review approval

```sh
python tools/sync_releases.py --catalogue ../logossoma \
  --prepare ../soma-release-review 1.6.2 1.6.3 1.6.4
```

the new path must not exist or be inside either input repository. the original
soma checkout must be clean. all target versions are verified before a clone is
created. the isolated clone has no configured remote. it has one commit per new
release, with a local lightweight tag, release date as author date, actual
commit date as committer date, and the original historical tag object IDs. an
already existing requested tag is checked, never moved; missing intermediate
registry versions or conflicts halt. the current runtime must match its current
tag and that tag must be an ancestor of HEAD. only the somatic core runtime
folder, README.md and LINEAGE.md change in the release commits. obsolete runtime
files disappear; the old SPEC.md remains explicitly historical ancillary
material, not a newly authenticated specification. the raw signed release
manifest is the current release record. exact file bytes and executable modes
are checked against the verified archive after committing. no source is executed.

```sh
git -C ../soma-release-review log --oneline --decorate somatic-core-1.6.1..HEAD
git -C ../soma-release-review diff --stat somatic-core-1.6.1 HEAD
git -C ../soma-release-review diff somatic-core-1.6.1 HEAD -- README.md LINEAGE.md
# use the existing verifier as a further independent online check:
(cd ../soma-release-review && python tools/verify.py somatic-core-1.6.2 somatic-core-1.6.3 somatic-core-1.6.4)
```

publication is intentionally not implemented. before any separately approved
publication, recheck the remote main commit and complete remote tag map against
the original local baseline, repeat the online verification, inspect every
commit and confirm any new tag is absent remotely. do not force push or use
`git push --tags`. publication requires a separate explicit approval of the
reviewed commit and exact tag targets.

## tests

```sh
python -m unittest discover -s tools -p 'test_sync_releases.py' -v
```

fixture signatures use an ephemeral test key, never the production key. the
review tests create temporary local git repositories and do not access a remote.
