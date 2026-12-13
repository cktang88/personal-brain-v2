"""Load only Heckmann's pinned public XLSX release. The raw cache is external."""
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

RECORD = "https://zenodo.org/api/records/15588170"
HASHES = json.loads(Path(__file__).with_name("hashes.json").read_text())
CACHE = Path.home() / ".cache" / "personal-brain" / "15588170"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def workbook(data):
    # The declared dimensions report A1 even though the filled area is A1:Z11.
    with ZipFile(io.BytesIO(data)) as archive:
        strings = ET.fromstring(archive.read("xl/sharedStrings.xml"))
        values = ["".join(t.text or "" for t in item.iter(NS + "t")) for item in strings]
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    table = []
    for i, row in enumerate(sheet.iter(NS + "row"), start=1):
        cells = []
        for j, cell in enumerate(row.findall(NS + "c")):
            if cell.attrib["r"] != f"{chr(65+j)}{i}":
                raise ValueError("Unexpected cell order")
            value = cell.findtext(NS + "v")
            cells.append(values[int(value)] if cell.get("t") == "s" else value)
        table.append(cells)
    if len(table) != 11 or any(len(r) != 26 or not all(r) for r in table):
        raise ValueError("Incomplete grid")
    return table


def load(cache=CACHE):
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    reference, poles, ratings = None, [], []
    for name, expected in sorted(HASHES.items()):
        path = cache / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(f"{RECORD}/files/{name}/content", timeout=40) as f:
                data = f.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
        header, *rows = workbook(data)
        if reference is None:
            reference = header
        if header != reference or (header[0], header[-1]) != ("0", "10"):
            raise ValueError("Inconsistent grid header")
        poles.extend((r[0], r[-1]) for r in rows)
        ratings.extend(r[1:-1] for r in rows)
    data = np.asarray(ratings, float)
    if data.shape != (100, 24) or not ((0 <= data) & (data <= 10)).all():
        raise ValueError("Unexpected grid ratings")
    return poles, data
