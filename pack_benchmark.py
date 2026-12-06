"""Make a small portable benchmark ZIP from a dataset folder/ZIP/TAR. No ML installs."""
import argparse
import hashlib
import json
import shutil
import tarfile
import urllib.request
import zipfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from driving_data import (drivebench_samples, dvbench_samples, read_annotations,
                          select_groups, validate_samples)

ANNOTATIONS_URL = 'https://huggingface.co/datasets/drive-bench/arena/resolve/main/drivebench-test.json'


def relative_media_path(value):
    text = str(value).replace('\\', '/')
    path = PurePosixPath(text)
    if path.is_absolute() or '..' in path.parts or ':' in text or not path.name:
        raise ValueError(f'Unsafe or absolute media path: {value}')
    return path.as_posix()


@contextmanager
def source_reader(source, wanted_names):
    """Index only relevant filenames; never extract an entire archive."""
    index = defaultdict(list)
    if source.is_dir():
        for path in source.rglob('*'):
            if path.name in wanted_names and path.is_file() and not path.is_symlink():
                index[path.name].append(path.relative_to(source).as_posix())

        @contextmanager
        def open_item(name):
            with (source / name).open('rb') as handle:
                yield handle
        yield index, open_item, {}
    elif zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            for item in archive.infolist():
                if not item.is_dir() and PurePosixPath(item.filename).name in wanted_names:
                    index[PurePosixPath(item.filename).name].append(item.filename)
            yield index, archive.open, {i.filename: i.header_offset for i in archive.infolist()}
    elif tarfile.is_tarfile(source):
        with tarfile.open(source, 'r:*') as archive:
            for item in archive.getmembers():
                if item.isfile() and PurePosixPath(item.name).name in wanted_names:
                    index[PurePosixPath(item.name).name].append(item.name)
            yield index, archive.extractfile, {i.name: i.offset_data for i in archive.getmembers()}
    else:
        raise ValueError('Source must be an existing dataset folder, ZIP, or TAR archive.')


def find_item(target, index):
    candidates = index.get(PurePosixPath(target).name, [])
    parts = PurePosixPath(target).parts
    # Full relative path first, then camera/file suffix (handles extra archive
    # wrapper folders), then a unique filename for differently organized data.
    for suffix in (parts, parts[-2:]):
        matches = [name for name in candidates if PurePosixPath(name).parts[-len(suffix):] == suffix]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f'Ambiguous media file {target}: {matches}')
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(f'Required media not found in your source: {target}')
    raise ValueError(f'Ambiguous media filename {target}: {candidates}')


def pack(source, annotations, dataset, output, limit=50, seed=42):
    source, output = Path(source), Path(output)
    if not source.exists():
        raise FileNotFoundError(f'Dataset not found: {source}')
    if output.exists():
        raise FileExistsError(f'Choose a new output filename; already exists: {output}')
    if output.suffix.lower() != '.zip' or limit < 0:
        raise ValueError('Output must end in .zip; limit must be >= 0.')
    if annotations is None:
        if dataset != 'drivebench':
            raise ValueError('DVBench requires --annotations pointing to the grouped question bank.')
        print('Downloading DriveBench question annotations (not the full images)...', flush=True)
        with urllib.request.urlopen(ANNOTATIONS_URL, timeout=60) as response:
            raw = response.read()
        rows = json.loads(raw.decode('utf-8-sig'))
    else:
        raw = Path(annotations).read_bytes()
        rows = read_annotations(annotations)
    converter = drivebench_samples if dataset == 'drivebench' else dvbench_samples
    all_samples, excluded = converter(rows)
    samples = select_groups(all_samples, limit, seed)
    validate_samples(samples)
    for sample in samples:
        if 'video' in sample:
            sample['video'] = relative_media_path(sample['video'])
        else:
            for image in sample['images']:
                image['path'] = relative_media_path(image['path'])
    targets = sorted({relative_media_path(p) for sample in samples for p in
                      ([sample['video']] if 'video' in sample else [i['path'] for i in sample['images']])})
    print(f'Selected {len(samples)} questions; locating {len(targets)} unique media files...', flush=True)
    prefix = output.stem
    if prefix in {'.', '..'} or ':' in prefix:
        raise ValueError('Invalid bundle filename.')
    manifest = dict(schema_version=1, dataset=dataset, media_root='.',
                    annotations_sha256=hashlib.sha256(raw).hexdigest(),
                    seed=seed, limit_groups=limit, excluded_non_mcq_rows=excluded,
                    available_groups=len({s['group_id'] for s in all_samples}),
                    selected_groups=len({s['group_id'] for s in samples}), samples=samples)
    total_bytes = 0
    with source_reader(source, {PurePosixPath(p).name for p in targets}) as (index, open_item, source_order):
        # Resolve everything before writing; missing media never reduces the subset.
        selected = {target: find_item(target, index) for target in targets}
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix('.zip.partial')
        # Exclusive creation avoids overwriting another interrupted build.
        with temporary.open('xb') as destination:
            try:
                with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_STORED) as bundle:
                    bundle.writestr(f'{prefix}/manifest.json', json.dumps(manifest, indent=2)+'\n')
                    # Source order avoids repeatedly rewinding compressed TARs.
                    for target, name in sorted(selected.items(), key=lambda item: source_order.get(item[1], 0)):
                        with open_item(name) as incoming, bundle.open(f'{prefix}/{target}', 'w', force_zip64=True) as outgoing:
                            shutil.copyfileobj(incoming, outgoing, length=1024*1024)
                        total_bytes += bundle.getinfo(f'{prefix}/{target}').file_size
            except BaseException:
                # The incomplete file is left with a .partial suffix for diagnosis.
                raise
        temporary.rename(output)
    return dict(questions=len(samples), groups=manifest['selected_groups'],
                media_files=len(targets), media_bytes=total_bytes,
                zip_bytes=output.stat().st_size, bundle_folder=prefix)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True, help='Downloaded dataset folder, ZIP, or TAR.')
    ap.add_argument('--annotations', type=Path, help='Optional for DriveBench; required for DVBench.')
    ap.add_argument('--dataset', choices=['drivebench', 'dvbench'], default='drivebench')
    ap.add_argument('--limit', type=int, default=50, help='Groups, preserving DVBench permutations; 0=all.')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--output', type=Path, default=Path('drivebench_pilot.zip'))
    args = ap.parse_args()
    result = pack(args.source, args.annotations, args.dataset, args.output, args.limit, args.seed)
    print(f'Created {args.output.resolve()}')
    print(f'{result["questions"]} questions, {result["media_files"]} media files; ZIP {result["zip_bytes"]/2**20:.1f} MiB.')
    print('Copy just this ZIP to Orin. Keep your full dataset on the laptop.')
    print('On Orin, inside ~/Fastv_VLM_token_pruning:')
    print(f'unzip {args.output.name}')
    print(f'.venv/bin/python benchmark_driving.py --manifest {result["bundle_folder"]}/manifest.json --output results/{result["bundle_folder"]} --k 2 --ratios 0.25 0.5 0.75')


if __name__ == '__main__':
    main()
