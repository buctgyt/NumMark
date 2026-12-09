"""Retrieve public primary-source leads; preserve failed HTTP responses as logs."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import requests

OUT = Path(__file__).resolve().parents[2] / "results/rp1_remaining3_v22/sources"
URLS = {
    "s05_icpr2016": "https://projet.liris.cnrs.fr/imagine/pub/proceedings/ICPR-2016/media/files/1109.pdf",
    "barni_publications": "https://clem.dii.unisi.it/~vipp/publications.html",
    "magli_publications": "https://www.telematica.polito.it/enrico-magli/",
    "gadew_publisher": "https://www.sciencedirect.com/science/article/pii/S0164121213001428",
    "author_pieas": "https://faculty.pieas.edu.pk/asifullah/publications.html",
}


def fetch(item):
    name, url = item
    try:
        response = requests.get(url, timeout=35)
        blob = response.content
        extension = ".pdf" if blob.startswith(b"%PDF") else ".html"
        path = OUT / (name + extension)
        path.write_bytes(blob)
        record = dict(
            url=url, final_url=response.url, status=response.status_code,
            bytes=len(blob), file=str(path),
            sha256=hashlib.sha256(blob).hexdigest(),
        )
    except requests.RequestException as error:
        record = dict(url=url, error=str(error))
    (OUT / (name + ".retrieval.json")).write_text(
        json.dumps(record, ensure_ascii=False, indent=2)
    )
    return dict(name=name, **record)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as executor:
        for result in executor.map(fetch, URLS.items()):
            print(json.dumps(result), flush=True)
