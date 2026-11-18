"""Read the packaged model manifest and resolve its coordinate and artifact paths."""

from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath


MANIFEST_DIGESTS = {
    '26192238f72effbdfe794b5e85a620e050346891b2e73d74739088a483f18fd9', # Original Windows paths
    'be7ddae5330e28c7602a8dc87213fe313a881eef6515e8d601f02cd88c6d1ecf', # Repository paths
}


def load_manifest(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    if digest not in MANIFEST_DIGESTS:
        raise ValueError(f'Changed model manifest: {path}')

    model_dir = path.parent
    project_root = model_dir.parents[2]

    def local_path(name):
        saved = PureWindowsPath(name)
        if saved.is_absolute():
            parts = saved.parts
            start = parts.index(model_dir.parent.name)
            tail = PureWindowsPath(*parts[start:]).relative_to(model_dir.parent.name, model_dir.name)
            return str(model_dir.joinpath(*tail.parts))
        return str(project_root.joinpath(*saved.parts))

    manifest = json.loads(data)
    for source in manifest['sources']:
        source['coordinates_archive'] = local_path(source['coordinates_archive'])
    manifest['artifact_sha256'] = {local_path(name): checksum for name, checksum in manifest['artifact_sha256'].items()}
    return manifest, digest
