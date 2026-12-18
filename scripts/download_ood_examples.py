"""Download small Wikimedia Commons example images for a smoke-test only."""
from pathlib import Path
from urllib.request import Request, urlopen

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "ood"
SOURCES = {
    "dog.jpg": "https://commons.wikimedia.org/wiki/Special:Redirect/file/Dog_photos.jpg?width=640",
    "car.jpg": "https://commons.wikimedia.org/wiki/Special:Redirect/file/Car_Photography.jpg?width=640",
    "landscape.jpg": "https://commons.wikimedia.org/wiki/Special:Redirect/file/Landscape_photo.JPG?width=640",
}

OUT.mkdir(parents=True, exist_ok=True)
for filename, url in SOURCES.items():
    target = OUT / filename
    if target.exists():
        print(f"Keeping existing {target}")
        continue
    request = Request(url, headers={"User-Agent": "FashionVisionAI-OOD-smoke-test/1.0"})
    with urlopen(request, timeout=60) as response:
        content = response.read()
    if not content.startswith(b"\xff\xd8"):
        raise RuntimeError(f"Unexpected image response for {filename}")
    target.write_bytes(content)
    print(f"Downloaded {target} ({len(content):,} bytes)")
