from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile


URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARCHIVE = DATA_DIR / "online_retail.zip"
TARGET = DATA_DIR / "Online Retail.xlsx"


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    urlretrieve(URL, ARCHIVE)
    with ZipFile(ARCHIVE) as archive:
        archive.extract("Online Retail.xlsx", DATA_DIR)
    ARCHIVE.unlink()


if __name__ == "__main__":
    main()
