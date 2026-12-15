"""Build and validate only the current release; never upload anything."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tarfile
from importlib.metadata import version as installed_version
from email import policy
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

# Only reviewed inference graphs and their runtime metadata may enter a distribution.
VAT_FILES = {
    'vat_invoice/detector.onnx': '343d661b57a157ae903d0a80b4626d72ade4cbf33cd4994558f1dff89f008301',
    'vat_invoice/model.json': '4cbd8978980d0fd4a20dcfbfaa0c20af556af64f908927d5b7839a1a752fb41a',
    'amount/amount.onnx': '2f80c3f4d87de7ebe464fb567e753077afbb41527101361c61d30c7afde4f1c8',
    'amount/amount.json': 'b015dbe3eb77c1a8beb43dea65b3eca4941eb4091956979993747efc6c75429e',
}


def validate_files(names, read, prefix):
    required = {prefix + 'cninvoice/weights/' + name: digest for name, digest in VAT_FILES.items()}
    for name in names:
        if name in required:
            if hashlib.sha256(read(name)).hexdigest() != required.pop(name):
                raise SystemExit(f'Model checksum mismatch: {name}')
            continue
        path = Path(name)
        if (path.is_absolute() or set(path.parts) & {'..', '.private', 'experiments', 'datasets'}
                or (path.suffix not in {'.py', '.md', '.toml'} and path.name not in
                    {'py.typed', 'LICENSE', 'METADATA', 'RECORD', 'WHEEL', 'entry_points.txt',
                     'PKG-INFO', '.gitignore'})):
            raise SystemExit(f'Unexpected distribution file: {name}')
    if required:
        raise SystemExit(f'Missing model files: {sorted(required)}')


def main():
    root = Path(__file__).resolve().parents[1]
    project = (root / 'pyproject.toml').read_text()
    version = re.search(r'^version = "([^"]+)"$', project, re.M).group(1)
    output = root / 'release' / version
    if output.exists():raise SystemExit('Release directory already exists; preserve it and use a new version.')
    if importlib.util.find_spec('twine') is None:raise SystemExit('Install build and twine before preparing a release.')
    from packaging.version import Version
    if Version(installed_version('twine')) < Version('7'):
        raise SystemExit('Install Twine >=7 for current distribution metadata support.')
    output.mkdir(parents=True)
    subprocess.run([sys.executable, '-m', 'build', '--outdir', str(output)], cwd=root, check=True)
    files = [output / f'cninvoice-{version}-py3-none-any.whl', output / f'cninvoice-{version}.tar.gz']
    for path in files:
        if not path.is_file():raise SystemExit('Expected release artifact is missing.')
    with ZipFile(files[0]) as zipped:
        names = zipped.namelist()
        metadata = BytesParser(policy=policy.default).parsebytes(zipped.read('cninvoice-'+version+'.dist-info/METADATA'))
        if metadata['Name'] != 'cninvoice' or metadata['Version'] != version:
            raise SystemExit('Distribution metadata does not match the intended release.')
        if metadata['License-Expression'] != 'MIT' or not any(name.endswith('/licenses/LICENSE') for name in names):
            raise SystemExit('MIT license metadata or license file is missing.')
        validate_files(names, zipped.read, '')
    with tarfile.open(files[1]) as source:
        if any(not (m.isfile() or m.isdir()) for m in source):
            raise SystemExit('Unexpected link or special file in source archive.')
        validate_files([m.name for m in source if m.isfile()],
                       lambda name: source.extractfile(name).read(), f'cninvoice-{version}/src/')
    subprocess.run([sys.executable, '-m', 'twine', 'check', '--strict', *map(str, files)], check=True)
    checksums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (output / 'SHA256SUMS').write_text(''.join(h+'  '+n+'\n' for n,h in checksums.items()))
    (output / 'release.json').write_text(json.dumps({'name':'cninvoice','version':version,
        'license':'MIT','files':checksums,'validation':'pass','uploaded':False}, indent=2))
    print(json.dumps({'release':str(output),'validation':'pass','uploaded':False}))


if __name__ == '__main__':main()
