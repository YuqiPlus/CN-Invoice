import hashlib
import json
import runpy
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from cninvoice import ReaderConfig
from cninvoice.bundles import bundle_components, bundle_paths
from cninvoice.ocr import RapidOCRBackend


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / 'models'
    paths = ['models/vat_invoice/detector.onnx', 'models/vat_invoice/model.json']
    paths += ['ocr/' + name for name in RapidOCRBackend.MODEL_FILES]
    files = {}
    for name in paths:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'model')
        files[name] = {'bytes': 5, 'sha256': hashlib.sha256(b'model').hexdigest()}
    manifest = {'format': 'cninvoice-model-bundle', 'version': 1,
                'specialists': {'vat_invoice': 'models/vat_invoice'}, 'ocr_models': 'ocr',
                'files': files}
    (root / 'bundle.json').write_text(json.dumps(manifest))
    return root, manifest


def save(root, manifest):
    (root / 'bundle.json').write_text(json.dumps(manifest))


def test_bundle_is_portable_and_only_configures_local_models(bundle, tmp_path):
    root, _ = bundle
    relocated = tmp_path / 'another-directory' / 'downloaded-models'
    shutil.copytree(root, relocated)
    config = ReaderConfig.from_bundle(relocated)
    assert config.recognizer == 'specialists'
    assert config.specialist_model_dirs == {'vat_invoice': relocated / 'models/vat_invoice'}
    assert config.ocr_model_dir == relocated / 'ocr'
    assert not config.ai_review and config.endpoint is None and config.api_key is None


def test_changed_model_bytes_are_rejected_even_if_size_is_unchanged(bundle):
    root, _ = bundle
    (root / 'ocr' / RapidOCRBackend.MODEL_FILES[0]).write_bytes(b'wrong')
    with pytest.raises(ValueError, match='checksum does not match'):
        ReaderConfig.from_bundle(root)


def test_required_runtime_files_cannot_be_omitted_from_checksums(bundle):
    root, manifest = bundle
    del manifest['files']['models/vat_invoice/model.json']
    save(root, manifest)
    with pytest.raises(ValueError, match='verified checksums'):
        ReaderConfig.from_bundle(root)


@pytest.mark.parametrize('path', ['../outside', '/outside', 'C:/outside', 'ocr\\outside'])
def test_manifest_cannot_escape_the_bundle(bundle, path):
    root, manifest = bundle
    manifest['ocr_models'] = path
    save(root, manifest)
    with pytest.raises(ValueError, match='paths must'):
        ReaderConfig.from_bundle(root)


def test_checksum_file_symlink_cannot_escape_the_bundle(bundle, tmp_path):
    root, _ = bundle
    external = tmp_path / 'external-model'
    external.write_bytes(b'model')
    path = root / 'models/vat_invoice/detector.onnx'
    path.unlink()
    path.symlink_to(external)
    with pytest.raises(ValueError, match='stay inside'):
        ReaderConfig.from_bundle(root)


def test_manifest_symlink_cannot_read_from_outside_bundle(bundle, tmp_path):
    root, manifest = bundle
    external = tmp_path / 'external.json'
    external.write_text(json.dumps(manifest))
    (root / 'bundle.json').unlink()
    (root / 'bundle.json').symlink_to(external)
    with pytest.raises(ValueError, match='local model bundle'):
        ReaderConfig.from_bundle(root)


@pytest.mark.parametrize('size', [True, -1, 0, 300 * 1024**2])
def test_invalid_or_oversized_file_declarations_are_rejected(bundle, size):
    root, manifest = bundle
    manifest['files']['models/vat_invoice/detector.onnx']['bytes'] = size
    save(root, manifest)
    with pytest.raises(ValueError, match='file size'):
        ReaderConfig.from_bundle(root)


def test_missing_ocr_file_is_rejected(bundle):
    root, _ = bundle
    (root / 'ocr' / RapidOCRBackend.MODEL_FILES[0]).unlink()
    with pytest.raises(ValueError, match='missing or has changed'):
        ReaderConfig.from_bundle(root)


def test_unknown_model_profile_is_rejected(bundle):
    root, manifest = bundle
    manifest['specialists'] = {'taxi_receipt': 'models/vat_invoice'}
    save(root, manifest)
    with pytest.raises(ValueError, match='Unsupported specialist'):
        ReaderConfig.from_bundle(root)


@pytest.mark.parametrize('content', ['[]', 'null', '{broken'])
def test_invalid_manifest_has_a_clear_error(bundle, content):
    root, _ = bundle
    (root / 'bundle.json').write_text(content)
    with pytest.raises(ValueError, match='model bundle'):
        ReaderConfig.from_bundle(root)


AMOUNT_METADATA = {'format': 'cninvoice-amount-ctc-v1', 'alphabet': '0123456789.-,¥',
                   'height': 32, 'width': 224}


@pytest.fixture
def amount_bundle(bundle):
    root, manifest = bundle
    manifest['amount_model'] = 'models/amount'
    directory = root / manifest['amount_model']
    directory.mkdir()
    for name, content in [('amount.json', json.dumps(AMOUNT_METADATA).encode()), ('amount.onnx', b'ctc')]:
        (directory / name).write_bytes(content)
        manifest['files']['models/amount/' + name] = {
            'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()}
    save(root, manifest)
    return root, manifest


@pytest.mark.parametrize('name', ['amount.json', 'amount.onnx'])
def test_amount_files_need_verified_checksums_even_for_legacy_callers(amount_bundle, name):
    root, manifest = amount_bundle
    path = root / 'models/amount' / name
    path.write_bytes(b'x' * path.stat().st_size)
    with pytest.raises(ValueError, match='checksum does not match'):
        bundle_paths(root)
    del manifest['files']['models/amount/' + name]
    save(root, manifest)
    with pytest.raises(ValueError, match='verified checksums'):
        bundle_components(root)


@pytest.mark.parametrize('path', [None, '../outside', '/outside', 'C:/outside', 'ocr\\outside'])
def test_amount_model_path_must_be_inside_bundle(amount_bundle, path):
    root, manifest = amount_bundle
    manifest['amount_model'] = path
    save(root, manifest)
    with pytest.raises(ValueError, match='paths must'):
        bundle_components(root)


def test_amount_directory_symlink_cannot_leave_bundle(amount_bundle, tmp_path):
    root, _ = amount_bundle
    directory = root / 'models/amount'
    outside = directory.rename(tmp_path / 'outside')
    directory.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='stay inside'):
        bundle_components(root)


def test_amount_model_requires_vat_specialist(amount_bundle):
    root, manifest = amount_bundle
    manifest['specialists'] = {'rail_einvoice': 'models/vat_invoice'}
    save(root, manifest)
    with pytest.raises(ValueError, match='vat_invoice'):
        bundle_components(root)


@pytest.mark.parametrize('changes', [
    {'format': 'other'}, {'alphabet': '0123'}, {'height': 32.0}, {'width': 320},
])
def test_incompatible_amount_model_rejected_even_with_valid_checksum(amount_bundle, changes):
    root, manifest = amount_bundle
    name = 'models/amount/amount.json'
    data = json.dumps({**AMOUNT_METADATA, **changes}).encode()
    (root / name).write_bytes(data)
    manifest['files'][name] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
    save(root, manifest)
    with pytest.raises(ValueError, match='amount model metadata'):
        bundle_components(root)


@pytest.mark.parametrize('include_amount', [False, True])
def test_builder_round_trip_preserves_legacy_api_and_omits_training_files(
        amount_bundle, tmp_path, monkeypatch, include_amount):
    root, _ = amount_bundle
    model = root / 'models/vat_invoice'
    (model / 'model.json').write_text(json.dumps({
        'document_profile': 'vat_invoice', 'architecture': 'test', 'fields': ['vat.total'],
        'input_size': 320, 'score_threshold': .35, 'parameters': 10, 'onnx_bytes': 5}))
    for name in ('LICENSE', 'MODEL_LICENSES.md', 'MODEL_CARD.md'):
        (root / name).write_text('test')
    script = Path(__file__).resolve().parents[1] / 'tools/build_model_bundle.py'
    argv = [str(script), '--model-dir', str(model), '--ocr-dir', str(root / 'ocr'),
            '--ocr-license-dir', str(root), '--model-card', str(root / 'MODEL_CARD.md'),
            '--output', str(tmp_path / 'out'), '--name', 'local']
    if include_amount:
        source = root / 'models/amount'
        (source / 'amount.json').write_text(json.dumps({**AMOUNT_METADATA, 'train_dir': 'private'}))
        (source / 'checkpoint.pt').write_bytes(b'not for publication')
        argv.extend(['--amount-model-dir', str(source)])
    monkeypatch.setattr(sys, 'argv', argv)
    runpy.run_path(str(script), run_name='__main__')
    with ZipFile(tmp_path / 'out/local.zip') as archive:
        archive.extractall(tmp_path / 'relocated')
    relocated = tmp_path / 'relocated/local'
    models, ocr, amount = bundle_components(relocated)
    assert bundle_paths(relocated) == (models, ocr)
    config = ReaderConfig.from_bundle(relocated)
    assert config.amount_model_dir == amount
    assert (config.create_reader().backend._amount_reader is not None) == include_amount
    manifest = json.loads((relocated / 'bundle.json').read_text())
    if include_amount:
        assert amount == relocated / 'models/amount'
        assert manifest['amount_model'] == 'models/amount'
        assert {p.name for p in amount.iterdir()} == {'amount.json', 'amount.onnx'}
        assert json.loads((amount / 'amount.json').read_text()) == AMOUNT_METADATA
    else:
        assert amount is None
        assert 'amount_model' not in manifest
        assert not (relocated / 'models/amount').exists()
