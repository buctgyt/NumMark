"""Fetch three authorized public UCI archives without modifying earlier data."""
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
SOURCES = [
    ('wine_quality_186', 186, 'wine+quality'),
    ('household_power_235', 235, 'individual+household+electric+power+consumption'),
    ('beijing_air_501', 501, 'beijing+multi+site+air+quality+data'),
]


def fetch():
    for name, uid, slug in SOURCES:
        folder = ROOT / 'data/raw' / name
        folder.mkdir(exist_ok=True)
        archive = folder / 'source.zip'
        url = f'https://archive.ics.uci.edu/static/public/{uid}/{slug}.zip'
        if not archive.exists():
            request = urllib.request.Request(url, headers={'User-Agent': 'RP1-research-benchmark/1.0'})
            with urllib.request.urlopen(request, timeout=120) as stream, archive.open('xb') as out:
                while block := stream.read(1024 * 1024):
                    out.write(block)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            members = z.namelist()
            for entry in z.infolist():
                if entry.is_dir():
                    continue
                rel = Path(entry.filename)
                assert not rel.is_absolute() and '..' not in rel.parts
                target = folder / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    with z.open(entry) as src, target.open('xb') as dst:
                        while block := src.read(1024 * 1024):
                            dst.write(block)
        receipt = dict(url=url, metadata_url=f'https://archive.ics.uci.edu/dataset/{uid}/{slug}',
                       license='CC BY 4.0; UCI dataset landing page',
                       bytes=archive.stat().st_size,
                       archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), members=members)
        p = folder / 'download.json'
        if p.exists():
            assert json.loads(p.read_text()) == receipt
        else:
            p.write_text(json.dumps(receipt, indent=2) + '\n')
        print(json.dumps(dict(source=name, **receipt)), flush=True)


if __name__ == '__main__':
    fetch()
