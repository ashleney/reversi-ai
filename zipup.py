"""Use .gitignore to zipup the current directory."""

import fnmatch
import os
import zipfile

with open(".gitignore", "r", encoding="utf-8") as file:
    patterns = [".git/", ".git", "*.zip"] + [
        line.rstrip("/") for line in file.read().splitlines() if not line.startswith("#")
    ]


with zipfile.ZipFile("reversi.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zipf:
    for dirpath, dirnames, filenames in os.walk("."):
        dirnames[:] = [d for d in dirnames if not any(fnmatch.fnmatch(d, pattern) for pattern in patterns)]

        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            if any(fnmatch.fnmatch(filepath, pattern) for pattern in patterns):
                continue

            print(filepath)
            zipf.write(filepath)
