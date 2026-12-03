"""Offline signed fixture tests. Never contact a remote or use the production key."""
import base64
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from cryptography.exceptions import InvalidSignature
import sync_releases as s


def archive(name='bundle/source/runtime.py', payload=b'new runtime\n', mode=0o644):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode='w:gz') as t:
        m = tarfile.TarInfo(name)
        m.size, m.mode = len(payload), mode
        t.addfile(m, io.BytesIO(payload))
    return data.getvalue()


class SyncTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cat = self.root/'catalogue-checkout'
        (self.cat/'catalogue/soma').mkdir(parents=True)
        self.key = Ed25519PrivateKey.generate()
        k = base64.b64encode(self.key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode()
        key_patch = patch.object(s.verify, 'RELEASE_KEY', k)
        key_patch.start()
        self.addCleanup(key_patch.stop)
        self.registry, self.blobs = {'releases': []}, {}
        for i, v in enumerate(s.DEFAULT):
            self.fixture(v, ['2026-11-29', '2026-11-30', '2026-12-03'][i])

    def fixture(self, v, date, bad_signature=False, wrong_identity=False, bundle=None):
        name = f'soma-somatic-core-{v}.tar.gz'
        bundle = archive(payload=v.encode(), mode=0o755) if bundle is None else bundle
        signed = {'runtime_id': s.RID, 'version': '9.0.0' if wrong_identity else v,
                  'statement': 1, 'released_on': date,
                  'bundle': {'name': name, 'sha256': s.digest(bundle), 'bytes': len(bundle)}}
        body = json.dumps(signed).encode()
        sig = self.key.sign(body)
        if bad_signature:
            sig = bytes([sig[0] ^ 1])+sig[1:]
        assets = {name: bundle, 'release.json': body, 'release.sig': sig}
        entry = {'version': v, 'released_on': date,
                 'files': [{'name': n, 'sha256': s.digest(b)} for n, b in assets.items()]}
        self.registry['releases'] = [x for x in self.registry['releases'] if x['version'] != v]+[entry]
        (self.cat/'catalogue/soma'/f'somatic-core-{v}.json').write_text(json.dumps({
            'runtime': {'runtime_id': s.RID}, 'release': {'version': v, 'released_on': date},
            'files': [{'name': n} for n in assets]}))
        self.blobs.update({f'/api/runtimes/{s.RID}/releases/{v}/files/{n}': b for n, b in assets.items()})

    def fetch(self, path):
        if path == f'/api/runtimes/{s.RID}':
            return json.dumps(self.registry).encode()
        return self.blobs[path]

    def release(self):
        return s.fetch_release(s.DEFAULT[0], self.cat, self.registry, self.fetch)

    def test_valid(self):
        record, files, modes = self.release()
        self.assertEqual(record['version'], '1.6.2')
        self.assertEqual(files['source/runtime.py'], b'1.6.2')
        self.assertTrue(modes['source/runtime.py'])

    def test_bad_signature_even_with_matching_registry_hash(self):
        self.fixture('1.6.2', '2026-11-29', bad_signature=True)
        with self.assertRaises(InvalidSignature):
            self.release()

    def test_tampered_bundle(self):
        k = next(k for k in self.blobs if '1.6.2' in k and k.endswith('.tar.gz'))
        self.blobs[k] += b'bad'
        with self.assertRaisesRegex(ValueError, 'sha256 mismatch'):
            self.release()

    def test_wrong_signed_version(self):
        self.fixture('1.6.2', '2026-11-29', wrong_identity=True)
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            self.release()

    def test_missing_asset(self):
        del self.blobs[next(k for k in self.blobs if '1.6.2' in k and k.endswith('release.sig'))]
        with self.assertRaises(KeyError):
            self.release()

    def test_path_traversal(self):
        self.fixture('1.6.2', '2026-11-29', bundle=archive('bundle/../evil'))
        with self.assertRaisesRegex(ValueError, 'unsafe archive path'):
            self.release()

    def test_metadata_collision(self):
        self.fixture('1.6.2', '2026-11-29', bundle=archive('bundle/release.sig'))
        with self.assertRaisesRegex(ValueError, 'collides'):
            self.release()

    def repo(self):
        repo = self.root/'soma'
        repo.mkdir()
        s.git(repo, 'init', '-q')
        s.git(repo, 'config', 'user.name', 'fixture')
        s.git(repo, 'config', 'user.email', 'fixture@localhost')
        folder = repo/s.FOLDER
        folder.mkdir(parents=True)
        (folder/'LOGOS_RELEASE.json').write_text(json.dumps({'version': '1.6.1'}))
        (folder/'SPEC.md').write_text('historical spec\n')
        (folder/'obsolete.py').write_text('old\n')
        (repo/'README.md').write_text('from v8 to somatic core 1.6.1.\npython3 tools/verify.py somatic-core-1.6.1\n'
            'specification: [`runtimes/somatic_core/SPEC.md`](runtimes/somatic_core/SPEC.md).\n')
        (repo/'LINEAGE.md').write_text('| somatic core | 2026-11 | `somatic-core-1.0.0` to `somatic-core-1.6.1` |\n')
        s.git(repo, 'add', '.')
        s.git(repo, 'commit', '-qm', 'baseline')
        s.git(repo, 'tag', '-a', 'v8', '-m', 'historical')
        s.git(repo, 'tag', 'somatic-core-1.6.1')
        return repo

    def test_full_review_clone_and_rerun(self):
        repo = self.repo()
        head = s.git(repo, 'rev-parse', 'HEAD')
        old = s.tags(repo)
        current, results, tags = s.preflight(repo, self.cat, s.DEFAULT, self.fetch)
        self.assertEqual(s.tags(repo), old)
        out = self.root/'review'
        s.prepare(repo, out, current, results, tags)
        self.assertEqual(s.git(repo, 'rev-parse', 'HEAD'), head)
        self.assertEqual(s.tags(repo), old)
        self.assertFalse(s.git(repo, 'status', '--porcelain'))
        self.assertFalse(s.git(out, 'remote'))
        self.assertEqual(len(s.tags(out)), len(old)+3)
        self.assertTrue(all(s.tags(out)[k] == v for k, v in old.items()))
        self.assertEqual(s.git(out, 'rev-list', '--count', 'somatic-core-1.6.1..HEAD').strip(), b'3')
        self.assertFalse((out/s.FOLDER/'obsolete.py').exists())
        self.assertIn('1.6.4', (out/'README.md').read_text())
        self.assertIn('2026-11 to 12', (out/'LINEAGE.md').read_text())
        self.assertEqual(s.preflight(out, self.cat, s.DEFAULT, self.fetch)[1], [])

    def test_gap_rejected(self):
        repo = self.repo()
        with self.assertRaisesRegex(ValueError, 'skips'):
            s.preflight(repo, self.cat, ['1.6.4'], self.fetch)

    def test_existing_conflicting_tag_rejected(self):
        repo = self.repo()
        s.git(repo, 'tag', 'somatic-core-1.6.2')
        with self.assertRaisesRegex(ValueError, 'git tree differs'):
            s.preflight(repo, self.cat, s.DEFAULT, self.fetch)

    def test_catalogue_date_mismatch(self):
        p = self.cat/'catalogue/soma/somatic-core-1.6.2.json'
        c = json.loads(p.read_text()); c['release']['released_on'] = '2026-11-28'; p.write_text(json.dumps(c))
        with self.assertRaisesRegex(ValueError, 'catalogue date mismatch'):
            self.release()


if __name__ == '__main__':
    unittest.main()
