"""Generate the Linux resource pack from installed RECORDs (run ON the server).

Usage (as the runtime user, inside the chain env, read-only):
  python -B gen_linux_resource_pack.py <ROOT> <names_json> > resource-pack-312-linux.json

<names_json> is a JSON list of {"name","modules"} taken from the Windows pack.
Distributions that are not installed (Windows-only, e.g. colorama) are skipped
and reported on stderr. The result must still pass Host verify_resource_pack.
"""
import hashlib
import importlib.metadata as metadata
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / 'module-registry/real_chain_runner/resources/json-repair-0.58.3/site-packages'))
from host.runtime import marker_environment, verify_resource_pack  # noqa: E402

items = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
profile = marker_environment()
pack = []
for item in items:
    try:
        dist = metadata.distribution(item['name'])
    except metadata.PackageNotFoundError:
        print('skipped (not installed): ' + item['name'], file=sys.stderr)
        continue
    files = []
    for path in dist.files or []:
        file = Path(dist.locate_file(path))
        if not file.is_file():
            raise RuntimeError('missing installed distribution file: ' + str(file))
        files.append({'path': str(path).replace('\\', '/'),
                      'sha256': hashlib.sha256(file.read_bytes()).hexdigest()})
    if not files:
        raise RuntimeError('empty installed RECORD: ' + item['name'])
    pack.append({'name': item['name'], 'version': dist.version, 'modules': item['modules'],
                 'files': files, 'marker_profile': profile})
verify_resource_pack(pack)
sys.stdout.write(json.dumps(pack, ensure_ascii=True, indent=2) + '\n')
