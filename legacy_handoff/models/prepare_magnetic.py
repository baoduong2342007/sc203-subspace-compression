"""Verify downloaded GitHub blobs and create a fixed Magnetic Tile split."""

import argparse
from base64 import b64decode
from hashlib import sha1, sha256
import json
from pathlib import Path

REPOSITORY = 'https://github.com/abin24/Magnetic-tile-defect-datasets.'
COMMIT = 'cc4eb530b57b9cb7225bf76023873043ffd50655'


def prepare(download, target):
    index = json.loads((download / 'source-index.json').read_text())
    if index['ref'] != COMMIT:
        raise ValueError('Unexpected dataset revision')
    expected = {row['path']: row for row in index['files']}
    discovered = set()
    target.mkdir(parents=True, exist_ok=True)
    for bundle in sorted(download.glob('part-*.jsonl')):
        with bundle.open() as stream:
            for line in stream:
                item = json.loads(line)
                metadata = expected[item['path']]
                payload = b64decode(item['base64'], validate=True)
                signature = sha1(f'blob {len(payload)}\0'.encode() + payload).hexdigest()
                if signature != metadata['sha'] or len(payload) != metadata['size']:
                    raise ValueError(f'Git blob verification failed for {item["path"]}')
                path = (target / item['path']).resolve()
                if not path.is_relative_to(target.resolve()):
                    raise ValueError('Unsafe archive path')
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                discovered.add(item['path'])
    missing = expected.keys() - discovered
    if missing:
        raise ValueError(f'{len(missing)} source files missing. First entries: {sorted(missing)[:5]}')
    clean = [item for item in expected if item.startswith('MT_Free/') and item.endswith('.jpg')]
    defective = sorted(item for item in expected if not item.startswith('MT_Free/') and item.endswith('.jpg'))
    seen = {expected[name]['sha'] for name in defective}
    seen_normal = set()
    normal = []
    for name in sorted(clean):
        digest = expected[name]['sha']
        if digest in seen:
            raise ValueError(f'Conflicting normal and defective labels for {name}')
        if digest not in seen_normal:
            normal.append(name)
            seen_normal.add(digest)
    normal.sort(key=lambda name: sha256(f'magnetic-split-0:{name}'.encode()).hexdigest())
    n_test = round(.20 * len(normal))
    n_cal = round(.20 * (len(normal) - n_test))
    records = [dict(path=name, split='test', label=0, mask=None) for name in normal[:n_test]]
    records.extend(dict(path=name, split='calibration') for name in normal[n_test:n_test + n_cal])
    records.extend(dict(path=name, split='build') for name in normal[n_test + n_cal:])
    records.extend(dict(path=name, split='test', label=1, mask=name[:-4] + '.png') for name in defective)
    for row in records:
        if row.get('mask') and row['mask'] not in expected:
            raise ValueError(f'Missing ground-truth mask for {row["path"]}')
    document = dict(dataset='Magnetic Tile Defect', repository=REPOSITORY, commit=COMMIT,
                    original_normals=len(clean), unique_normals=len(normal), records=records)
    (target / 'manifest.json').write_text(json.dumps(document, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(normal=len(normal), anomaly=len(defective), build=len(normal) - n_test - n_cal,
                          calibration=n_cal, test=n_test + len(defective))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.download, args.output)
