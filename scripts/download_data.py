"""Downloads the UCI Bank Marketing dataset (bank-full.csv) into data/.

The repository already includes data/bank-full.csv; use this to re-download it.
Source: Moro, Cortez & Rita (2014), UCI Machine Learning Repository, CC BY 4.0.
"""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
DATA = Path(__file__).resolve().parents[1] / "data"


def main():
    DATA.mkdir(exist_ok=True)
    outer = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL, timeout=60).read()))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("bank.zip")))
    for name in ("bank-full.csv", "bank-names.txt"):
        (DATA / name).write_bytes(inner.read(name))
        print("wrote", DATA / name)


if __name__ == "__main__":
    main()
