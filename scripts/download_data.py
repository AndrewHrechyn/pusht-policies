"""Download and extract the Push-T dataset (Chi et al., 2023) into data/."""
import argparse
import urllib.request
import zipfile
from pathlib import Path

URL = "https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip"

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "pusht" / "pusht_cchi_v7_replay.zarr").exists():
        print("already there:", out / "pusht" / "pusht_cchi_v7_replay.zarr")
    else:
        z = out / "pusht.zip"
        if not z.exists():
            print("downloading", URL)
            urllib.request.urlretrieve(URL, z)
        zipfile.ZipFile(z).extractall(out)
        print("extracted to", out / "pusht")
