"""Download the RAG-Multi-Corpus Markdown files into data/raw (already bundled in this repo).

    python download_data.py            # skips if data/raw already has files
    python download_data.py --force    # re-download
"""
import argparse
import os
import re
import shutil
import urllib.request
import zipfile

ZIP_URL = "https://github.com/udayallu/RAG-Multi-Corpus/archive/refs/heads/main.zip"
RAW_DIR = os.path.join("data", "raw")


def safe_name(name: str) -> str:
    """Windows cannot store  < > : " / \\ | ? *  in file names (e.g. 'ASK Zia - 24:7 ...')."""
    return re.sub(r'[<>:"/\\|?*]', "_", name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    os.makedirs(RAW_DIR, exist_ok=True)
    existing = [f for f in os.listdir(RAW_DIR) if f.endswith(".md")]
    if existing and not args.force:
        print(f"data/raw already contains {len(existing)} Markdown files. Use --force to re-download.")
        return

    zip_path, tmp_dir = "dataset.zip", "temp_unzip"
    try:
        print("Downloading the RAG-Multi-Corpus dataset...")
        urllib.request.urlretrieve(ZIP_URL, zip_path)

        print("Extracting files...")
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(tmp_dir)

        print("Moving Markdown files to data/raw...")
        count = 0
        for root, _dirs, files in os.walk(tmp_dir):
            for file in files:
                if file.endswith(".md") and file.lower() != "readme.md":
                    shutil.copy(os.path.join(root, file), os.path.join(RAW_DIR, safe_name(file)))
                    count += 1
        print(f"Success! {count} Markdown files are in {RAW_DIR}.")
    finally:  # always clean up, even if something failed half-way
        if os.path.exists(zip_path):
            os.remove(zip_path)
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
