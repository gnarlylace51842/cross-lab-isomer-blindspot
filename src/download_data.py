"""
Download the public spectral archives used in this study.

  python src/download_data.py

Fetches (into ./data):
  - MassBank 2026.03 NIST-format MSP  (~137 MB)  from the MassBank-data GitHub release
  - MoNA experimental LC-MS/MS MSP    (~342 MB zip -> ~1.1 GB)  from the MoNA REST API

These files are excluded from the git repo (see .gitignore); this script
reproduces them. After downloading, run the pipeline (see README).
"""
import os
import zipfile
import requests

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA, exist_ok=True)

MASSBANK_URL = ("https://github.com/MassBank/MassBank-data/releases/download/"
                "2026.03/MassBank_NISTformat.msp")
# MoNA "LC-MS/MS Spectra" (experimental MS2) predefined export, MSP format:
MONA_URL = ("https://mona.fiehnlab.ucdavis.edu/rest/downloads/retrieve/"
            "4ebf9d78-f0d4-470c-b8cb-afc5f6241584")


def download(url, dest):
    if os.path.exists(dest):
        print(f"exists, skipping: {dest}")
        return
    print(f"downloading {url}\n  -> {dest}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    print(f"  done ({os.path.getsize(dest)/1e6:.0f} MB)")


def main():
    download(MASSBANK_URL, os.path.join(DATA, "MassBank_NISTformat.msp"))
    zpath = os.path.join(DATA, "MoNA-LC-MSMS.msp.zip")
    download(MONA_URL, zpath)
    print("unzipping MoNA export ...")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(DATA)
    print("data ready in ./data")


if __name__ == "__main__":
    main()
