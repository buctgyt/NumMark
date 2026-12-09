"""Allowlisted local example assets, with source and preparation provenance."""
from .csv_data import file_hash
from .service import ROOT, InputError, read_json

EXAMPLES = {'bike-regression': ROOT / 'data/derived/system_web_examples_v1/bike_regression'}


def load_example(example_id):
    if not isinstance(example_id, str) or example_id not in EXAMPLES:
        raise InputError('示例不存在')
    directory = EXAMPLES[example_id]
    manifest = read_json(directory / 'manifest.json')
    path = directory / 'bike_hourly_regression.csv'
    if manifest['filename'] != path.name or file_hash(path) != manifest['sha256']:
        raise InputError('示例数据版本已改变，请重新生成并核查示例')
    return path, manifest


def example_catalog():
    return [{'id': key, 'name': '共享单车 · 真实回归', 'rows': 17379} for key in EXAMPLES]


def source_provenance(source_sha256):
    """Attach provenance only to a byte-identical prepared example, never its filename alone."""
    for directory in EXAMPLES.values():
        manifest = read_json(directory / 'manifest.json')
        if manifest['sha256'] == source_sha256:
            return {**manifest['provenance'], 'prepared_sha256': source_sha256}
    return None
