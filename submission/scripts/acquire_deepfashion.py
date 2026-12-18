"""Attempt official public DeepFashion resources without login/CAPTCHA bypass."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "data" / "metadata" / "deepfashion_acquisition.json"
OFFICIAL_PAGE = "https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/AttributePrediction.html"
GOOGLE_RESOURCES = {
    "coarse_annotations": "https://drive.google.com/drive/folders/0B7EVK8r0v71pWWxJeGVqMjRkUVE",
    "standard_images": "https://drive.google.com/drive/folders/0B7EVK8r0v71pekpRNUlMS3Z5cUk",
}
BAIDU_SHARE = "https://pan.baidu.com/s/1PwJq0U2UPBWKkZvOR2lefQ"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-images", action="store_true", help="Download the full official image folder if public access permits")
    args = parser.parse_args()
    state = {"checked_utc": datetime.now(timezone.utc).isoformat(), "official_page": OFFICIAL_PAGE,
             "google_drive": {}, "baidu": {"url": BAIDU_SHARE, "status": "not_attempted",
                                             "note": "If the official share asks for verification, complete it manually in a browser."}}
    try:
        import gdown
    except ImportError:
        state["google_drive"]["status"] = "gdown_missing"
        state["google_drive"]["note"] = "Install the optional gdown utility to try public Google Drive downloads."
    else:
        for resource, url in GOOGLE_RESOURCES.items():
            if resource == "standard_images" and not args.download_images:
                state["google_drive"][resource] = {"status": "not_attempted", "url": url}
                continue
            target = ROOT / "data" / "raw" / ("Img" if resource == "standard_images" else "Anno_coarse")
            try:
                result = gdown.download_folder(url=url, output=str(target), quiet=False, use_cookies=False)
                success = bool(result)
                state["google_drive"][resource] = {"status": "downloaded" if success else "access_blocked_or_empty",
                                                   "url": url, "target": str(target.relative_to(ROOT))}
            except Exception as exc:  # Record the actual access failure; never try credentials or bypasses.
                state["google_drive"][resource] = {"status": "access_blocked_or_failed", "url": url,
                                                   "error": f"{type(exc).__name__}: {exc}"}
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(json.dumps(state, indent=2))
    print(f"Acquisition status: {STATUS}")


if __name__ == "__main__":
    main()
