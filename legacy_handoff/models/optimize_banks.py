"""Repack the deployed Hybrid Agreement banks without changing their contents."""

from hashlib import sha256
from io import BytesIO
import json
import lzma
from pathlib import Path
import sys
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src/core'))
from lossless_bank import pack_channel_major, unpack_channel_major


def repack_npz(payload):
    with np.load(BytesIO(payload), allow_pickle=False) as source:
        fields = dict(source)
    bank = fields.pop('bank')
    candidates = []
    for center in (False, True):
        channels, offset = pack_channel_major(bank, center=center)
        if not np.array_equal(bank, unpack_channel_major(channels, offset)):
            raise ValueError('Repacked codes differ from the original bank')
        metadata = {} if offset is None else {'channel_offset': offset}
        stream = BytesIO()
        np.savez(stream, bank_channels=channels, **metadata, **fields)
        # A single literal context works well for adjacent codes of one channel.
        candidates.append(lzma.compress(
            stream.getvalue(), filters=[dict(id=lzma.FILTER_LZMA2, preset=6, lc=0, pb=0)]))
    return min(candidates, key=len)


def write_member(archive, name, payload, compression):
    archive.writestr(ZipInfo(name), payload, compress_type=compression)


def repack(payload):
    target = BytesIO()
    with ZipFile(BytesIO(payload)) as source, ZipFile(target, 'w') as bank:
        for member in source.infolist():
            name, original = member.filename, source.read(member)
            if name in ('fine.bank', 'coarse.bank', 'mid.bank', 'deep.bank'):
                head_payload = original
                if name in ('mid.bank', 'deep.bank'):
                    with ZipFile(BytesIO(original)) as inner:
                        head_payload = inner.read('bank.npz')
                content = repack_npz(head_payload)
                if len(content) < member.compress_size:
                    write_member(bank, name.replace('.bank', '.npz.xz'), content, ZIP_STORED)
                    continue
            write_member(bank, name, original, member.compress_type)
    candidate = target.getvalue()
    return candidate if len(candidate) < len(payload) else payload


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--checkpoints',
        type=Path,
        default=ROOT / 'checkpoints' if (ROOT / 'checkpoints' / 'manifest.json').exists() else ROOT / 'models',
        help='Directory containing manifest.json and banks/',
    )
    args = parser.parse_args()
    models = args.checkpoints
    manifest = json.loads((models / 'manifest.json').read_text(encoding='utf-8'))
    destination = models / 'banks-compact'
    destination.mkdir(exist_ok=True)
    files = {}
    for path, info in manifest['files'].items():
        source = ROOT / path
        if not source.exists():
            source = models / Path(path).relative_to('models') if Path(path).parts[0] == 'models' else models / path
        if source.parent != models / 'banks':
            files[path] = info
            continue
        original = source.read_bytes()
        if len(original) != info['bytes'] or sha256(original).hexdigest() != info['sha256']:
            raise ValueError(f'Source bank checksum mismatch for {source.name}')
        content = repack(original)
        target = destination / source.name
        temporary = target.with_suffix('.tmp')
        temporary.write_bytes(content)
        temporary.replace(target)
        files[target.relative_to(models).as_posix()] = dict(
            bytes=len(content), sha256=sha256(content).hexdigest())
        print(f'{source.stem}: {len(original)} -> {len(content)} bytes', flush=True)
    target = models / 'compact-manifest.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(manifest, files=files), indent=2) + '\n', encoding='utf-8')
    temporary.replace(target)


if __name__ == '__main__':
    main()
