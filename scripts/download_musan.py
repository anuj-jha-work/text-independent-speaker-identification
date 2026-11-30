from pathlib import Path
import urllib.request

URL = "https://openslr.trmal.net/resources/17/musan.tar.gz"
DEST = Path("data/archives/musan/musan.tar.gz")
DEST.parent.mkdir(parents=True, exist_ok=True)

request = urllib.request.Request(URL, method="HEAD")
with urllib.request.urlopen(request, timeout=30) as response:
    total = int(response.headers["Content-Length"])

if DEST.exists() and DEST.stat().st_size == total:
    print("Archive already downloaded:", DEST)
    raise SystemExit(0)

existing = DEST.stat().st_size if DEST.exists() else 0

if existing:
    print(f"Resuming from {existing:,} bytes...")
    request = urllib.request.Request(
        URL, headers={"Range": f"bytes={existing}-"}
    )
    response = urllib.request.urlopen(request, timeout=60)

    if response.status != 206:
        response.close()
        print("Server did not resume the download. Restarting.")
        DEST.unlink()
        existing = 0
    else:
        with open(DEST, "ab") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
        response.close()

if existing == 0:
    urllib.request.urlretrieve(URL, DEST)

if DEST.stat().st_size != total:
    raise RuntimeError(
        f"Download incomplete: {DEST.stat().st_size:,} / {total:,} bytes"
    )

print(f"Download complete: {DEST}")
print(f"Size: {DEST.stat().st_size / (1024**3):.2f} GiB")