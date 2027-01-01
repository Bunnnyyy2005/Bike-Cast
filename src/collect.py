"""Collect pinned months from the official public bucket."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
from time import sleep
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import pandas as pd
import requests

BUCKET = "https://s3.amazonaws.com/capitalbikeshare-data/"
MONTHS = pd.period_range("2018-01", "2026-11", freq="M").strftime("%Y%m").tolist()


def inventory(months):
    response = requests.get(BUCKET, timeout=60)
    response.raise_for_status()
    files = {}
    for node in ET.fromstring(response.content).findall("{*}Contents"):
        name = node.findtext("{*}Key")
        files[name] = (int(node.findtext("{*}Size")), node.findtext("{*}ETag"))
    rows = []
    for month in months:
        name = f"{month}-capitalbikeshare-tripdata.zip"
        size, etag = files[name]
        rows.append(dict(month=month, name=name, url=BUCKET+name, size=size, etag=etag))
    return rows


def collect(root, months=MONTHS):
    raw = Path(root) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = raw.parent / "manifest.csv"
    old = {}
    if manifest.exists():
        old = pd.read_csv(manifest, dtype=str).set_index("name").to_dict("index")

    def fetch(row):
        path = raw / row["name"]
        tmp = path.with_suffix(".part")
        previous = old.get(path.name, {})
        for attempt in range(4):
            try:
                cached = path.exists() and path.stat().st_size == row["size"]
                cached = cached and previous.get("etag", row["etag"]) == row["etag"]
                if cached and previous.get("sha256"):
                    cached = sha256(path.read_bytes()).hexdigest() == previous["sha256"]
                if not cached:
                    with requests.get(row["url"], stream=True, timeout=(20, 120)) as res:
                        res.raise_for_status()
                        if res.headers.get("ETag", row["etag"]) != row["etag"]:
                            raise ValueError("Archive changed during collection")
                        with tmp.open("wb") as stream:
                            for block in res.iter_content(1024*512):
                                stream.write(block)
                candidate = path if cached else tmp
                if candidate.stat().st_size != row["size"]:
                    raise ValueError("Incomplete file")
                with ZipFile(candidate) as z:
                    if not any(n.lower().endswith(".csv") for n in z.namelist()) or z.testzip():
                        raise ValueError("Invalid archive")
                digest = sha256(candidate.read_bytes()).hexdigest()
                if not cached:
                    tmp.replace(path)
                return dict(row, sha256=digest)
            except Exception as exc:
                if attempt == 3:
                    print(row["month"], str(exc), flush=True)
                    return None
                sleep(2**attempt)

    rows = inventory(months)
    done = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for item in pool.map(fetch, rows):
            if item:
                done.append(item)
                pd.DataFrame(done).to_csv(manifest, index=False)
                if len(done) % 10 == 0:
                    print(f"{len(done)}/{len(rows)} verified", flush=True)
    if len(done) != len(rows):
        raise RuntimeError("Incomplete collection. Rerun this cell to resume.")
    return pd.DataFrame(done)
