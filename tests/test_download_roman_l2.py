"""Offline checks with synthetic metadata and bytes; never query MAST."""

import importlib.util
import io
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

from astropy.table import Table
import pytest

SPEC = importlib.util.spec_from_file_location(
    'download_roman_l2', Path(__file__).parents[1] / 'scripts' / 'download_roman_l2.py',
)
downloader = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(downloader)


def product_table():
    return Table(rows=[
        ('rTEST_a_cal.asdf', 'rTEST_a', 'rTEST_a/rTEST_a_cal.asdf', 12),
        ('rTEST_a_uncal.asdf', 'rTEST_a', 'rTEST_a/rTEST_a_uncal.asdf', 100),
        ('rTEST_a_coadd.asdf', 'rTEST_a', 'rTEST_a/rTEST_a_coadd.asdf', 100),
        ('rOTHER_b_cal.asdf', 'rOTHER_b', 'rOTHER_b/rOTHER_b_cal.asdf', 12),
        ('rTEST_a_cal.asdf', 'rTEST_a', 'rTEST_a/rTEST_a_cal.asdf', 12),
    ], names=('filename', 'dataset', 'uri', 'size'))


def test_only_requested_l2_and_no_duplicates():
    selected = downloader.select_l2(product_table(), {'rTEST_a'}, ['rTEST*'])
    assert list(selected['filename']) == ['rTEST_a_cal.asdf']


def test_unsafe_filename_rejected():
    products = product_table()[:1]
    products['filename'] = ['../rTEST_a_cal.asdf']
    with pytest.raises(ValueError, match='Unsafe'):
        downloader.select_l2(products, {'rTEST_a'}, ['*'])


def test_conflicting_product_level_rejected():
    products = product_table()[:1]
    products['productLevel'] = [1]
    with pytest.raises(ValueError, match='conflicts'):
        downloader.select_l2(products, {'rTEST_a'}, ['rTEST*'])


def test_conflicting_duplicate_rejected():
    products = product_table()[[0, 4]]
    products['size'][1] += 1
    with pytest.raises(ValueError, match='Conflicting'):
        downloader.select_l2(products, {'rTEST_a'}, ['rTEST*'])


def test_pagination_covers_all_results():
    missions = Mock()
    missions.query_criteria.side_effect = [
        Table({'fileSetName': ['rTEST_a', 'rTEST_b']}),
        Table({'fileSetName': ['rTEST_c']}),
    ]
    result = downloader.query_all(missions, 'rTEST*', 2)
    assert list(result['fileSetName']) == ['rTEST_a', 'rTEST_b', 'rTEST_c']
    assert [call.kwargs['offset'] for call in missions.query_criteria.call_args_list] == [0, 2]
    assert all(call.kwargs['productLevel'] == '2' for call in missions.query_criteria.call_args_list)


def test_repeated_page_rejected():
    missions = Mock()
    missions.query_criteria.return_value = Table({'fileSetName': ['rTEST_a']})
    with pytest.raises(RuntimeError, match='pagination'):
        downloader.query_all(missions, 'rTEST*', 1)


def test_no_matches():
    missions = Mock()
    missions.query_criteria.return_value = Table({'fileSetName': []})
    assert downloader.query_all(missions, 'rTEST*', 2) is None


def test_output_containment_and_permissions(tmp_path):
    root = tmp_path / 'restricted'
    root.mkdir(mode=0o700)
    assert downloader.private_directory(root / 'data', root) == root / 'data'
    with pytest.raises(ValueError):
        downloader.private_directory(tmp_path / 'outside', root)
    (root / 'escape').symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        downloader.private_directory(root / 'escape' / 'outside', root)
    root.chmod(0o755)
    with pytest.raises(PermissionError):
        downloader.private_directory(root, root)


def test_atomic_download_and_skip(tmp_path):
    product = product_table()[0]
    missions = Mock()

    def transfer(uri, *, local_path, cache, verbose):
        assert local_path.endswith('.part')
        assert cache and verbose  # verbose=True is required for streaming in Astroquery.
        Path(local_path).write_bytes(b'#ASDF 1.0.0\n')
        return 'COMPLETE', None, None

    missions.download_file.side_effect = transfer
    assert downloader.download_one(missions, product, tmp_path, 1) == 'COMPLETE'
    assert not list(tmp_path.glob('*.part'))
    assert downloader.download_one(missions, product, tmp_path, 1) == 'SKIPPED'
    assert missions.download_file.call_count == 1


@pytest.mark.parametrize('payload', [b'#ASDF', b'<html>error!'])
def test_bad_download_never_promoted(tmp_path, payload):
    missions = Mock()

    def transfer(uri, *, local_path, **kwargs):
        Path(local_path).write_bytes(payload)
        return 'COMPLETE', None, None

    missions.download_file.side_effect = transfer
    assert downloader.download_one(missions, product_table()[0], tmp_path, 1) == 'ERROR'
    assert not (tmp_path / 'rTEST_a_cal.asdf').exists()


def test_retry_and_clear_stale_range_header(tmp_path):
    missions = Mock()
    missions._session = SimpleNamespace(headers={'Range': 'bytes=5-11'})
    calls = []

    def transfer(uri, *, local_path, **kwargs):
        calls.append(uri)
        if len(calls) == 1:
            Path(local_path).write_bytes(b'#ASDF')
            raise ConnectionError('Synthetic interrupted transfer')
        assert 'Range' not in missions._session.headers
        Path(local_path).write_bytes(b'#ASDF 1.0.0\n')
        return 'COMPLETE', None, None

    missions.download_file.side_effect = transfer
    with patch.object(downloader.time, 'sleep'):
        assert downloader.download_one(missions, product_table()[0], tmp_path, 2) == 'COMPLETE'


def test_symlink_download_target_rejected(tmp_path):
    target = tmp_path / 'rTEST_a_cal.asdf'
    target.symlink_to(tmp_path / 'elsewhere')
    with pytest.raises(ValueError, match='symlink'):
        downloader.download_one(Mock(), product_table()[0], tmp_path, 1)


def test_worker_sessions_do_not_share_mutable_auth_or_range_headers():
    class Client:
        def __init__(self, *, mission):
            self.mission = mission
            self._session = SimpleNamespace(headers={}, cookies={})

    original = Client(mission='roman')
    original.cache_location = Path('synthetic-cache')
    original._authenticated = True
    original._session.headers = {'Accept': 'application/json', 'Range': 'bytes=5-11'}
    original._session.cookies = {'mast_token': 'synthetic-token'}
    worker = downloader.clone_download_client(original)
    assert worker._authenticated
    assert worker._session.cookies == original._session.cookies
    worker._session.cookies.clear()
    worker._session.headers['Range'] = 'bytes=8-11'
    assert original._session.cookies == {'mast_token': 'synthetic-token'}
    assert original._session.headers['Range'] == 'bytes=5-11'


def test_four_parallel_workers_and_progress(tmp_path):
    products = Table(rows=[(f'rTEST_{i}_cal.asdf', 12) for i in range(8)], names=('filename', 'size'))
    barrier = threading.Barrier(4)
    manifest, console = io.StringIO(), io.StringIO()

    def make_client(missions):
        return SimpleNamespace(owner=threading.get_ident())

    def transfer(client, product, directory, attempts):
        assert client.owner == threading.get_ident()
        barrier.wait(timeout=10)  # All four downloads must actually run concurrently.
        return 'SKIPPED' if product['filename'] == 'rTEST_0_cal.asdf' else 'COMPLETE'

    with patch.object(downloader, 'clone_download_client', side_effect=make_client) as clone, \
         patch.object(downloader, 'download_one', side_effect=transfer):
        assert downloader.download_parallel(Mock(), products, tmp_path, 3, 4, manifest, console) == 0
    assert clone.call_count == 4
    entries = [json.loads(line) for line in manifest.getvalue().splitlines()]
    assert len(entries) == 8
    assert len({entry['filename'] for entry in entries}) == 8
    assert '[8/8] 100.0% files' in console.getvalue()
    assert 'GiB' in console.getvalue()
    assert 'rTEST' not in console.getvalue()


def test_worker_exception_recorded_as_failure(tmp_path):
    manifest, console = io.StringIO(), io.StringIO()
    with patch.object(downloader, 'clone_download_client', return_value=Mock()), \
         patch.object(downloader, 'download_one', side_effect=ValueError('Synthetic worker error')):
        assert downloader.download_parallel(Mock(), product_table()[:1], tmp_path, 1, 4, manifest, console) == 1
    assert json.loads(manifest.getvalue())['status'] == 'ERROR'
    assert '1 failed' in console.getvalue()
