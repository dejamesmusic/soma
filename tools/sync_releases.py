#!/usr/bin/env python3
"""Audit official somatic core releases; optionally prepare a disposable review clone.

Run from a clean soma checkout with a separate logossoma catalogue checkout.
No push, remote writes, force-tagging or runtime execution. Default is audit only.
"""
from __future__ import annotations

import argparse
import base64
from datetime import date
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import tempfile

import verify  # existing soma tools/verify.py; pinned runtime signing key
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

RID = 'soma.somatic_core'
PREFIX = 'somatic-core-'
FOLDER = 'runtimes/somatic_core'
BASE = '1.6.1'
DEFAULT = ['1.6.2', '1.6.3', '1.6.4']
MAX_UNPACKED = 512 * 1024 * 1024
MAX_FILES = 20000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def version_key(v):
    require(re.fullmatch(r'(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)', v), 'invalid version: '+v)
    return tuple(map(int, v.split('.')))


def git(cwd, *args, env=None):
    return subprocess.run(['git', '-c', 'core.hooksPath=/dev/null', '-C', str(cwd), *args],
                          check=True, stdout=subprocess.PIPE, env=env).stdout


def hashes(files):
    result = {}
    for f in files:
        n, h = f['name'], f['sha256']
        require(n not in result and isinstance(h, str) and re.fullmatch('[0-9a-f]{64}', h),
                'duplicate name or invalid registry hash: '+n)
        result[n] = h
    return result


def safe_archive(name, data):
    """Validate tar metadata before using the existing verifier's byte unpacker."""
    seen, modes, total = set(), {}, 0
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as t:
        for m in t:
            n = m.name.rstrip('/')
            parts = n.split('/')
            require(n and not n.startswith('/') and '\\' not in n and
                    all(p not in ('', '.', '..') and p.casefold() != '.git' and
                        not p.endswith((' ', '.')) and not any(c in p for c in ':*?<>|"') and
                        not any(ord(c) < 32 or ord(c) == 127 for c in p) for p in parts),
                    'unsafe archive path: '+repr(n))
            require(n.casefold() not in seen, 'duplicate archive path: '+n)
            seen.add(n.casefold())
            require(len(seen) <= MAX_FILES, 'too many archive entries')
            require(m.isdir() or (m.isfile() and not m.issparse()), 'unsupported archive entry: '+n)
            if m.isfile():
                total += m.size
                require(total <= MAX_UNPACKED, 'archive too large')
                modes[n] = bool(m.mode & 0o111)
    require(modes, 'empty bundle')
    tops = {n.split('/', 1)[0] for n in modes}
    if len(tops) == 1 and all('/' in n for n in modes):
        modes = {n.split('/', 1)[1]: mode for n, mode in modes.items()}
    files = verify.unpacked(name, data)
    require(files.keys() == modes.keys(), 'unpacker disagrees with checked archive')
    require(not (set(files) & verify.ADDED), 'bundle collides with mirror metadata; review manually')
    folded = {n.casefold() for n in files}
    for n in files:
        require(n.split('/')[0].casefold() not in {x.casefold() for x in verify.ADDED}, 'metadata collision')
        require(not any(str(p).casefold() in folded for p in PurePosixPath(n).parents), 'file/directory collision')
    return files, modes


def fetch_release(version, catalogue, registry, fetch=None):
    fetch = fetch or verify.fetch
    version_key(version)
    cat = json.loads((catalogue / 'catalogue/soma' / (PREFIX+version+'.json')).read_bytes())
    require(cat['runtime']['runtime_id'] == RID and cat['release']['version'] == version,
            'catalogue identity mismatch')
    cat_release = cat['release']
    matching = [r for r in registry['releases'] if r['version'] == version]
    require(len(matching) == 1, 'registry missing or duplicates '+version)
    pub = matching[0]
    names = [f'soma-somatic-core-{version}.tar.gz', 'release.json', 'release.sig']
    expected = hashes(pub['files'])
    require(set(expected) == set(names) == {f['name'] for f in cat['files']}, 'unexpected release file set')
    require(len(cat['files']) == len(names), 'duplicate catalogue file')
    endpoint = f'/api/runtimes/{RID}/releases/{version}'
    blobs = {}
    for n in ['release.json', 'release.sig', names[0]]:
        blobs[n] = fetch(endpoint+'/files/'+n)
        require(digest(blobs[n]) == expected[n], 'sha256 mismatch: '+version+'/'+n)
        if n == 'release.sig':
            # Mandatory, raw Ed25519 signature over the original manifest bytes.
            Ed25519PublicKey.from_public_bytes(base64.b64decode(verify.RELEASE_KEY, validate=True)).verify(
                blobs[n], blobs['release.json'])
    signed = json.loads(blobs['release.json'])
    require(signed['runtime_id'] == RID and signed['version'] == version and signed['statement'] == 1,
            'signed release identity mismatch')
    require(date.fromisoformat(signed['released_on']).isoformat() == signed['released_on'], 'invalid signed release date')
    require(signed['released_on'] == cat_release['released_on'], 'catalogue date mismatch')
    if pub.get('released_on') is not None:
        require(pub['released_on'] == signed['released_on'], 'registry date mismatch')
    bundle = signed['bundle']
    require(bundle['name'] == names[0] and bundle['sha256'] == expected[names[0]] and
            bundle['bytes'] == len(blobs[names[0]]), 'signed bundle binding mismatch')
    files, modes = safe_archive(names[0], blobs[names[0]])
    record = {'runtime_id': RID, 'version': version, 'released': signed['released_on'],
              'files': [{'name': n, 'sha256': expected[n]} for n in names], 'source': verify.SITE+endpoint}
    files.update({'LOGOS_RELEASE.json': (json.dumps(record, indent=1)+'\n').encode(),
                  'release.json': blobs['release.json'], 'release.sig': blobs['release.sig']})
    modes.update({n: False for n in verify.ADDED if n in files})
    print(f'{version}: verified three hashes, Ed25519, signed bundle identity/size/date; {len(files)-3} source files')
    return record, files, modes


def tags(repo):
    # Snapshot actual tag objects, not just peeled commit IDs.
    return dict(line.split(' ', 1) for line in git(repo, 'for-each-ref',
                '--format=%(refname) %(objectname)', 'refs/tags').decode().splitlines())


def tree_bytes(repo, ref):
    names = git(repo, 'ls-tree', '-r', '-z', '--name-only', ref, '--', FOLDER).decode().split('\0')
    return {n[len(FOLDER)+1:]: git(repo, 'show', f'{ref}:{n}') for n in names if n}


def check_tree(repo, ref, files, modes):
    actual = tree_bytes(repo, ref)
    # SPEC.md is existing ancillary documentation, not a signed bundle member.
    actual.pop('SPEC.md', None)
    require(actual == files, 'git tree differs from verified payload: '+ref)
    for entry in git(repo, 'ls-tree', '-r', '-z', ref, '--', FOLDER).decode().split('\0'):
        if entry:
            meta, path = entry.split('\t', 1)
            n = path[len(FOLDER)+1:]
            if n in modes:
                require(meta.split()[0] == ('100755' if modes[n] else '100644'), 'git mode mismatch: '+n)


def update_docs(repo, old, new, date):
    def edit(name, changes):
        p = repo / name
        text = p.read_text()
        for a, b in changes:
            require(text.count(a) == 1, 'documentation anchor missing or ambiguous: '+name+' / '+a)
            text = text.replace(a, b, 1)
        p.write_text(text)
    edit('README.md', [(f'from v8 to somatic core {old}.', f'from v8 to somatic core {new}.'),
                       (f'tools/verify.py {PREFIX+old}\n', f'tools/verify.py {PREFIX+new}\n')])
    p = repo / 'README.md'
    text = p.read_text()
    old_spec = 'specification: [`runtimes/somatic_core/SPEC.md`](runtimes/somatic_core/SPEC.md).'
    new_spec = ('historical specification: [`runtimes/somatic_core/SPEC.md`](runtimes/somatic_core/SPEC.md). '
                'for current release details, see [`release.json`](runtimes/somatic_core/release.json).')
    if old_spec in text:
        require(text.count(old_spec) == 1, 'ambiguous specification link')
        p.write_text(text.replace(old_spec, new_spec))
    else:
        require(new_spec in text, 'specification link changed; review manually')
    lineage = repo / 'LINEAGE.md'
    line = lineage.read_text()
    old_range = f'`{PREFIX+old}` |'
    require(line.count(old_range) == 1, 'lineage tag anchor mismatch')
    line = line.replace(old_range, f'`{PREFIX+new}` |')
    if date.startswith('2026-12') and '| somatic core | 2026-11 |' in line:
        line = line.replace('| somatic core | 2026-11 |', '| somatic core | 2026-11 to 12 |')
    lineage.write_text(line)


def preflight(repo, catalogue, versions, fetch=None):
    fetch = fetch or verify.fetch
    require(versions == sorted(set(versions), key=version_key), 'versions must be unique and ascending')
    registry = json.loads(fetch(f'/api/runtimes/{RID}'))
    current = json.loads(git(repo, 'show', 'HEAD:'+FOLDER+'/LOGOS_RELEASE.json'))['version']
    require('refs/tags/'+PREFIX+current in tags(repo), 'current release tag missing')
    require(tree_bytes(repo, 'HEAD') == tree_bytes(repo, PREFIX+current),
            'current runtime differs from its historical tag')
    git(repo, 'merge-base', '--is-ancestor', PREFIX+current, 'HEAD')
    require(versions and all(version_key(v) >= version_key(BASE) for v in versions), 'unsupported release range')
    # No skipping a published intermediate release, including when starting after a partial sync.
    pending = sorted({r['version'] for r in registry['releases'] if version_key(current) < version_key(r['version']) <= version_key(versions[-1])}, key=version_key)
    require(pending == [v for v in versions if version_key(v) > version_key(current)], 'requested range skips a registry release')
    results = []
    known = tags(repo)
    for v in versions:
        record, files, modes = fetch_release(v, catalogue, registry, fetch)
        tag = PREFIX+v
        if 'refs/tags/'+tag in known:
            check_tree(repo, tag, files, modes)
            require(version_key(v) <= version_key(current), 'tag ahead of current mirror; reconcile manually')
            print(tag+': existing tag verified; left untouched')
        else:
            require(version_key(v) > version_key(current), 'missing historical tag; do not backfill automatically')
            results.append((record, files, modes))
    return current, results, known


def prepare(repo, out, current, results, old_tags):
    require(not out.exists(), 'output already exists')
    require(not git(repo, 'status', '--porcelain', '--untracked-files=all'), 'source checkout must be clean')
    require(tags(repo) == old_tags, 'source tags changed during audit')
    if not results:
        print('nothing to prepare')
        return
    base = git(repo, 'rev-parse', 'HEAD').decode().strip()
    require(json.loads(git(repo, 'show', base+':'+FOLDER+'/LOGOS_RELEASE.json'))['version'] == current,
            'source HEAD changed during audit')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='soma-review-', dir=out.parent) as tmp:
        clone = Path(tmp)/'review'
        git(repo, 'clone', '--no-local', '--no-hardlinks', '--no-checkout', str(repo), str(clone))
        git(clone, 'remote', 'remove', 'origin')  # no configured push destination
        git(clone, 'checkout', '-b', 'release-sync-review', base)
        require(tags(clone) == old_tags, 'clone did not preserve every historical tag object')
        for record, files, modes in results:
            v = record['version']
            folder = clone/FOLDER
            require(not folder.is_symlink() and not folder.parent.is_symlink(), 'runtime directory is a symlink')
            require(not (folder/'SPEC.md').is_symlink(), 'ancillary specification is a symlink')
            spec = (folder/'SPEC.md').read_bytes() if (folder/'SPEC.md').is_file() else None
            shutil.rmtree(folder)
            folder.mkdir(parents=True)
            if spec is not None:
                (folder/'SPEC.md').write_bytes(spec)
            for n, data in files.items():
                p = folder/n
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
                p.chmod(0o755 if modes[n] else 0o644)
            update_docs(clone, current, v, record['released'])
            git(clone, 'add', '-A', '-f', '--', FOLDER, 'README.md', 'LINEAGE.md')
            env = dict(os.environ, GIT_AUTHOR_DATE=record['released']+'T00:00:00Z')
            git(clone, '-c', 'user.name=soma release sync', '-c', 'user.email=release-sync@localhost',
                '-c', 'commit.gpgsign=false', 'commit', '-m', 'mirror '+PREFIX+v, env=env)
            check_tree(clone, 'HEAD', files, modes)
            git(clone, '-c', 'tag.gpgsign=false', 'tag', PREFIX+v)  # local review tag only
            current = v
        require(all(tags(clone).get(k) == h for k, h in old_tags.items()), 'historical tag changed')
        require(tags(repo) == old_tags and git(repo, 'rev-parse', 'HEAD').decode().strip() == base,
                'source changed during preparation')
        clone.rename(out)
    print('review clone:', out, '(no remote configured; nothing published)')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=Path.cwd())
    p.add_argument('--catalogue', type=Path, required=True, help='local logossoma checkout')
    p.add_argument('--prepare', type=Path, help='new path for isolated review clone (local writes only)')
    p.add_argument('versions', nargs='*', default=DEFAULT)
    args = p.parse_args()
    try:
        repo, cat = args.repo.resolve(), args.catalogue.resolve()
        current, results, old_tags = preflight(repo, cat, args.versions)
        if args.prepare:
            out = args.prepare.resolve()
            require(not out.is_relative_to(repo) and not out.is_relative_to(cat), 'review clone must be outside input repos')
            prepare(repo, out, current, results, old_tags)
        else:
            print('audit only; would prepare:', ', '.join(r['version'] for r, _, _ in results) or 'nothing')
    except Exception as e:
        p.exit(1, f'blocked: {type(e).__name__}: {e}\n')


if __name__ == '__main__':
    main()
