#!/usr/bin/env python3
"""Download Roman L2 science data; credentials are entered only at a terminal.

All runtime files stay below /data/yongdaz/roman_com (including logs and caches).
Requires astroquery and astropy. No RomanXYZ installation is needed.
L2 suffix reference: https://roman-docs.stsci.edu/data-handbook/wfi-data-levels-and-products
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import fnmatch
import getpass
import json
import logging
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import time
import traceback
import warnings

DATA_ROOT = Path('/data/yongdaz/roman_com')


def private_directory(path: Path, root: Path = DATA_ROOT) -> Path:
    """Resolve symlinks before enforcing containment; require owner-only directories."""
    root = root.resolve()
    path = path.expanduser().resolve()
    if not path.is_relative_to(root):
        raise ValueError('Output must be inside the commissioning data root')
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    for directory in (path, *path.parents):
        info = directory.stat()
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
            raise PermissionError('Commissioning directories must be owned by you and mode 700')
        if directory == root:
            break
    return path


def query_all(missions, filesets: str, page_size: int):
    from astropy.table import unique, vstack

    pages, seen, offset = [], set(), 0
    while True:
        page = missions.query_criteria(
            select_cols=['fileSetName', 'productLevel', 'exposure_type'],
            exposure_type='WFI_IMAGE,WFI_SPECTRAL', fileSetName=filesets,
            productLevel='2', limit=page_size, offset=offset,
            sort_by='fileSetName', sort_desc=False,
        )
        if not len(page):
            break
        ids = {str(value).strip() for value in page['fileSetName']}
        if not ids - seen:
            raise RuntimeError('Query pagination repeated a page; refusing an incomplete selection')
        seen.update(ids)
        pages.append(page)
        offset += len(page)
        if len(page) < page_size:
            break
    if not pages:
        return None
    return unique(vstack(pages, metadata_conflicts='silent'), keys='fileSetName')


def select_l2(products, datasets: set[str], patterns: list[str]):
    """Allow only calibrated ASDF files belonging to the requested datasets."""
    required = {'filename', 'uri', 'dataset', 'size'}
    if not required.issubset(products.colnames):
        raise ValueError('Product response lacks required identity or byte-size columns')
    indices, names = [], {}
    for index, row in enumerate(products):
        name, dataset = str(row['filename']).strip(), str(row['dataset']).strip()
        if dataset not in datasets or not any(fnmatch.fnmatchcase(name, p) for p in patterns):
            continue
        if not name.endswith('_cal.asdf'):
            continue
        if Path(name).name != name or name in ('.', '..'):
            raise ValueError('Unsafe product filename')
        for column in ('productLevel', 'product_level', 'calib_level'):
            if column in products.colnames and str(row[column]).strip().upper() not in ('2', '2.0', 'L2'):
                raise ValueError('Calibrated suffix conflicts with product-level metadata')
        size = int(row['size'])
        if size <= 0 or float(row['size']) != size or not str(row['uri']).strip():
            raise ValueError('Product has no valid byte size or download URI')
        identity = (str(row['uri']), size)
        if name in names:
            if names[name] != identity:
                raise ValueError('Conflicting products share an output filename')
            continue
        names[name] = identity
        indices.append(index)
    return products[indices]


def valid_file(path: Path, size: int) -> bool:
    if path.is_symlink():
        raise ValueError('Refusing a symlink at a download destination')
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open('rb') as stream:
        return stream.read(5) == b'#ASDF'


def download_one(missions, product, directory: Path, attempts: int) -> str:
    name, size = str(product['filename']).strip(), int(product['size'])
    target = directory / name
    partial = directory / (name + '.part')
    if valid_file(target, size):
        return 'SKIPPED'
    if partial.is_symlink():
        raise ValueError('Refusing a symlink at a partial download destination')
    for attempt in range(attempts):
        try:
            # Astroquery streams with verbose=True; verbose=False buffers the entire file.
            status, message, _ = missions.download_file(
                str(product['uri']), local_path=str(partial), cache=True, verbose=True,
            )
            if status != 'COMPLETE':
                raise OSError(f'Download status {status}: {message}')
            if not valid_file(partial, size):
                partial.unlink(missing_ok=True)
                raise OSError('Downloaded file failed byte-size or ASDF-header validation')
            partial.replace(target)
            return 'COMPLETE'
        except Exception:
            traceback.print_exc()
            # Some Astroquery versions leave this header after an interrupted range request.
            missions._session.headers.pop('Range', None)
            if attempt + 1 == attempts:
                return 'ERROR'
            time.sleep(min(2 ** attempt, 30))
    return 'ERROR'


def clone_download_client(missions):
    """Give each worker its own HTTP session, cookies, and mutable Range header."""
    client = type(missions)(mission=missions.mission)
    client.cache_location = missions.cache_location
    client._session.headers.update(missions._session.headers)
    client._session.headers.pop('Range', None)
    client._session.cookies = missions._session.cookies.copy()
    client._authenticated = missions._authenticated
    return client


def download_parallel(missions, products, directory, attempts, workers, manifest, console):
    local = threading.local()

    def transfer(product):
        if not hasattr(local, 'client'):
            local.client = clone_download_client(missions)
        return download_one(local.client, product, directory, attempts)

    total = len(products)
    total_bytes = sum(int(row['size']) for row in products)
    finished = failures = completed_bytes = 0
    interactive = console.isatty()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = {executor.submit(transfer, row): row for row in products}
        try:
            while pending:
                done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                for future in done:
                    product = pending.pop(future)
                    try:
                        status = future.result()
                    except Exception:
                        traceback.print_exc()
                        status = 'ERROR'
                    finished += 1
                    failures += status == 'ERROR'
                    if status in ('COMPLETE', 'SKIPPED'):
                        completed_bytes += int(product['size'])
                    manifest.write(json.dumps({
                        'time_utc': datetime.now(timezone.utc).isoformat(),
                        'filename': str(product['filename']), 'expected_bytes': int(product['size']),
                        'status': status,
                    }) + '\n')
                partial_bytes = 0
                active = 0
                for future, product in pending.items():
                    if future.running():
                        active += 1
                        partial = directory / (str(product['filename']).strip() + '.part')
                        try:
                            partial_bytes += min(partial.stat().st_size, int(product['size']))
                        except FileNotFoundError:
                            pass  # A worker may have just renamed its completed file.
                progress = (
                    f'[{finished}/{total}] {100 * finished / total:.1f}% files | '
                    f'{(completed_bytes + partial_bytes) / 1024**3:.2f}/{total_bytes / 1024**3:.2f} GiB | '
                    f'{active} active | {failures} failed'
                )
                print(f'\r{progress:<110}' if interactive else progress,
                      end='' if interactive else '\n', file=console, flush=True)
        except BaseException:
            for future in pending:
                future.cancel()
            raise
        finally:
            if interactive:
                print(file=console, flush=True)
    return failures


def run_download(args, output: Path, console) -> int:
    from astroquery import cache_conf, log
    from astroquery.mast.missions import MastMissions

    # Cached HTTP responses can contain authentication cookies. Do not persist them.
    cache_conf.cache_active = False
    log.setLevel(logging.WARNING)
    missions = MastMissions(mission='roman')
    missions.cache_location = output / '.cache' / 'astroquery'
    token = None
    try:
        # Do not fall back to an echoed prompt when a secure terminal is unavailable.
        with warnings.catch_warnings():
            warnings.simplefilter('error', getpass.GetPassWarning)
            token = getpass.getpass('MAST API token (hidden): ', stream=console).strip()
        if not token:
            raise ValueError('Empty API token')
        missions.login(token=token, store_token=False)
    finally:
        token = None

    print('Authenticated. Querying all matching Level 2 datasets...', file=console, flush=True)
    results = query_all(missions, args.filesets, args.page_size)
    if results is None:
        print('No matching Level 2 datasets found.', file=console, flush=True)
        return 1
    results.write(output / 'query_results.ecsv', format='ascii.ecsv', overwrite=True)
    products = missions.get_product_list(results)
    products.write(output / 'associated_products.ecsv', format='ascii.ecsv', overwrite=True)
    patterns = [p.strip() for p in args.filesets.split(',') if p.strip()]
    datasets = {str(value).strip() for value in results['fileSetName']}
    selected = select_l2(products, datasets, patterns)
    if not len(selected):
        raise RuntimeError('No matching Level 2 calibrated ASDF products were found')
    covered = {str(value).strip() for value in selected['dataset']}
    if datasets - covered:
        raise RuntimeError('Some matching datasets have no eligible L2 product; refusing an incomplete download')
    selected.write(output / 'selected_l2_products.ecsv', format='ascii.ecsv', overwrite=True)
    total_bytes = sum(int(value) for value in selected['size'])
    print(f'Selected {len(selected)} L2 files ({total_bytes / 1024**3:.2f} GiB total).',
          file=console, flush=True)
    if args.query_only:
        print('Query only: metadata saved; no science files downloaded.', file=console, flush=True)
        return 0
    data_dir = private_directory(output / 'data')
    print(f'Downloading with {args.workers} workers...', file=console, flush=True)
    with (output / 'download_manifest.jsonl').open('a', buffering=1) as manifest:
        failures = download_parallel(
            missions, selected, data_dir, args.attempts, args.workers, manifest, console,
        )
    print(f'Finished: {len(selected) - failures} complete or already present; {failures} failed.',
          file=console, flush=True)
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--filesets', required=True, help='Comma-separated fileSetName wildcard patterns')
    parser.add_argument('--output', type=Path, default=DATA_ROOT / 'commissioning' / 'mast_l2')
    parser.add_argument('--query-only', action='store_true', help='Save metadata without downloading science files')
    parser.add_argument('--page-size', type=int, default=1000)
    parser.add_argument('--attempts', type=int, default=3)
    parser.add_argument('--workers', type=int, default=4, help='Parallel download workers (default: 4)')
    args = parser.parse_args()
    if args.page_size <= 0 or args.attempts <= 0 or args.workers <= 0 or not args.filesets.strip(' ,'):
        parser.error('Page size, attempts, workers, and fileset patterns must be nonempty/positive')
    if not sys.stdin.isatty():
        parser.error('Run in an interactive terminal to enter the API token securely')
    os.umask(0o077)
    console = sys.stderr
    try:
        output = private_directory(args.output)
        for key, folder in (('XDG_CACHE_HOME', '.cache'), ('XDG_CONFIG_HOME', '.config'), ('TMPDIR', '.tmp')):
            os.environ[key] = str(private_directory(output / folder))
        tempfile.tempdir = os.environ['TMPDIR']
    except Exception as exc:
        print(f'Setup failed ({type(exc).__name__}): {exc}', file=console)
        return 1
    # Third-party messages can contain restricted filenames, so redirect them locally.
    log_path = output / 'download.log'
    print(f'Output: {output}\nPrivate log: {log_path}', file=console, flush=True)
    with log_path.open('a', buffering=1) as log_stream, redirect_stdout(log_stream), redirect_stderr(log_stream):
        try:
            return run_download(args, output, console)
        except KeyboardInterrupt:
            print('Interrupted. Rerun the same command to continue.', file=console, flush=True)
            return 130
        except Exception as exc:
            traceback.print_exc()
            print(f'Failed ({type(exc).__name__}). See the private download.log for details.',
                  file=console, flush=True)
            return 1


if __name__ == '__main__':
    raise SystemExit(main())
