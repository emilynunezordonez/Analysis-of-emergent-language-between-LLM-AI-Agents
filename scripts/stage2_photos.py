"""Build the stage-2 photo dataset from openly licensed Wikimedia Commons photos.

Two steps, so that a person chooses the photos:

1. ``candidates``: search Commons (by default within "Quality images") for each category,
   keep only JPEG photos under CC0 / public domain / CC BY / CC BY-SA without
   restrictions (e.g. personality rights), and download a 960 px preview of each, with
   its license data, into a candidates folder. ``contact`` makes numbered contact sheets
   of the previews, to look through them.
2. ``build``: from a selection file (which candidates, with their labels), download the
   960 px version again, crop it to a centred square (optionally shifted), resize it to
   512 x 512, and write ``images/<id>.jpg``, ``metadata.json`` and ``ATTRIBUTION.md``.

The labels in the selection file are proposals. They are used only to analyse errors and
are never shown to the agents. ``"checked": false`` marks labels nobody has verified yet.

Usage::

    python scripts/stage2_photos.py --contact <your URL or email> candidates --out /tmp/cands --per-category 30
    python scripts/stage2_photos.py contact --candidates /tmp/cands
    python scripts/stage2_photos.py --contact <your URL or email> build --candidates /tmp/cands --selection data/stage2/selection.json --out data/stage2

Wikimedia's robot policy (https://w.wiki/4wJS) asks automated clients to identify themselves
with contact information and not to hammer the servers: pass ``--contact`` (a URL or email of
the person running the script; it goes into the User-Agent header). Without it, Commons stops
serving images after a few dozen requests (HTTP 429). Requests are paced (``--pause``).
"""

from __future__ import annotations

import argparse
import html
import http.client
import io
import json
import random
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "EmergentLanguageDatasetBuilder/0.1 (academic research; {contact})"
_contact = "no contact given"
CATEGORIES = {
    "car": ["car", "automobile"],
    "bike": ["bicycle"],
    "house": ["cottage", "farmhouse", "villa", "bungalow"],  # "house" alone matches house sparrows and interiors
    "flower": ["flower"],
    "animal": ["dog", "cat", "horse", "cow", "bird", "deer"],
}
ALLOWED = re.compile(r"^(cc0|public domain|pd\b|cc[ -]by(-sa)?[ -][1-4]\.0)", re.IGNORECASE)
THUMB_WIDTH = 960
SIZE = 512


def _get(url: str, pause: float, tries: int = 10) -> bytes:
    """GET with pacing; on 429/5xx waits for ``Retry-After`` (or an exponential backoff, at most 2 min) and retries."""
    wait = pause
    for attempt in range(tries):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT.format(contact=_contact)}), timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            retry_after = error.headers.get("Retry-After", "")
            wait = min(120.0, max(float(retry_after) if retry_after.isdigit() else 0.0, pause * 2 ** (attempt + 1))) + random.uniform(0, 3)
        except (http.client.IncompleteRead, urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == tries - 1:
                raise
            wait = min(120.0, pause * 2 ** (attempt + 1))
    raise RuntimeError("unreachable")


def _text(value: str | None) -> str:
    """Plain text of an extmetadata value (which is often HTML)."""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", value or "")).split())


def search(term: str, limit: int, pause: float, quality_only: bool = True) -> list[dict[str, Any]]:
    # intitle: the subject is named in the file title, so it is usually the main subject, not a detail of a street scene
    query = f"intitle:{term} incategory:Quality_images" if quality_only else f"intitle:{term}"
    params = {"action": "query", "format": "json", "generator": "search", "gsrsearch": query, "gsrnamespace": 6, "gsrlimit": min(limit, 50),
              "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": THUMB_WIDTH}
    data = json.loads(_get(API + "?" + urllib.parse.urlencode(params), pause))
    out = []
    for page in (data.get("query") or {}).get("pages", {}).values():
        info = page["imageinfo"][0]
        meta = info.get("extmetadata", {})
        value = lambda key: (meta.get(key) or {}).get("value")
        out.append({
            "title": page["title"], "search_term": term, "width": info["width"], "height": info["height"], "mime": info["mime"],
            "thumb_url": info.get("thumburl", "").split("?")[0], "file_url": info["url"], "page_url": info["descriptionurl"],
            "license": _text(value("LicenseShortName")), "license_url": value("LicenseUrl"), "author": _text(value("Artist")),
            "credit": _text(value("Credit")), "description": _text(value("ImageDescription"))[:300], "restrictions": _text(value("Restrictions")),
            "categories": _text(value("Categories")),
        })
    return out


def acceptable(c: dict[str, Any]) -> bool:
    ratio = c["width"] / c["height"]
    return (c["mime"] == "image/jpeg" and bool(ALLOWED.match(c["license"])) and not c["restrictions"] and 0.6 <= ratio <= 1.9
            and min(c["width"], c["height"]) >= 800 and bool(c["thumb_url"]))


def thumb_url(c: dict[str, Any]) -> str:
    """The 960 px thumbnail on upload.wikimedia.org (the API may name another thumbnail host)."""
    return re.sub(r"^https://[^/]+/", "https://upload.wikimedia.org/", c["thumb_url"])


def cmd_candidates(args: argparse.Namespace) -> None:
    out = Path(args.out)
    (out / "previews").mkdir(parents=True, exist_ok=True)
    index_path = out / "candidates.json"
    found: dict[str, list[dict[str, Any]]] = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
    for category, terms in CATEGORIES.items():
        if (args.categories and category not in args.categories) or category in found:
            continue  # categories already in candidates.json are kept as they are (their previews match their ids)
        kept, seen = [], set()
        per_term = max(args.per_category // len(terms), 10)
        for term in terms:
            for c in search(term, per_term * 2, args.pause):
                if c["title"] in seen or not acceptable(c):
                    continue
                seen.add(c["title"])
                kept.append(c)
                if sum(1 for k in kept if k["search_term"] == term) >= per_term:
                    break
        for index, c in enumerate(kept):
            c["candidate_id"] = f"{category}_{index:02d}"
            path = out / "previews" / f"{c['candidate_id']}.jpg"
            if not path.exists():
                path.write_bytes(_get(thumb_url(c), args.pause))
        found[category] = kept
        index_path.write_text(json.dumps(found, indent=2, ensure_ascii=False), encoding="utf-8")  # saved per category
        print(f"{category}: {len(kept)} candidates", flush=True)


def cmd_contact(args: argparse.Namespace) -> None:
    root = Path(args.candidates)
    sheets = root / "sheets"
    sheets.mkdir(exist_ok=True)
    previews = sorted((root / "previews").glob("*.jpg"))
    by_cat: dict[str, list[Path]] = {}
    for p in previews:
        by_cat.setdefault(p.stem.rsplit("_", 1)[0], []).append(p)
    cell, cols = 240, 4
    for cat, paths in by_cat.items():
        for start in range(0, len(paths), 12):
            chunk = paths[start:start + 12]
            sheet = Image.new("RGB", (cols * cell, ((len(chunk) + cols - 1) // cols) * cell), "white")
            draw = ImageDraw.Draw(sheet)
            for i, p in enumerate(chunk):
                im = ImageOps.fit(Image.open(p).convert("RGB"), (cell - 8, cell - 28))
                x, y = (i % cols) * cell, (i // cols) * cell
                sheet.paste(im, (x + 4, y + 24))
                draw.text((x + 6, y + 6), p.stem, fill="black")
            sheet.save(sheets / f"{cat}_{start // 12}.jpg", quality=85)
    print(f"sheets in {sheets}")


def square(image: Image.Image, shift: float = 0.0) -> Image.Image:
    """Centred square crop, shifted along the long side by ``shift`` in [-1, 1] (-1 = left/top edge), resized to 512."""
    w, h = image.size
    side = min(w, h)
    free = max(w, h) - side
    offset = int(round(free / 2 * (1 + max(-1.0, min(1.0, shift)))))
    box = (offset, 0, offset + side, side) if w >= h else (0, offset, side, offset + side)
    return image.crop(box).resize((SIZE, SIZE), Image.LANCZOS)


def cmd_build(args: argparse.Namespace) -> None:
    candidates = json.loads((Path(args.candidates) / "candidates.json").read_text(encoding="utf-8"))
    by_id = {c["candidate_id"]: c for cat in candidates.values() for c in cat}
    selection = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    records, attribution = [], ["# Photo attribution", "",
                                "All photos are from Wikimedia Commons, under the licenses listed. Each was cropped to a centred square and resized to 512 x 512 px for this dataset; nothing else was changed.", "",
                                "| Image | Original | Author | License |", "|---|---|---|---|"]
    for entry in selection:
        c = by_id[entry["candidate_id"]]
        preview = Path(args.candidates) / "previews" / f"{entry['candidate_id']}.jpg"
        raw = preview.read_bytes() if preview.exists() else _get(thumb_url(c), args.pause)
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        square(image, float(entry.get("shift", 0.0))).save(out / "images" / f"{entry['image_id']}.jpg", quality=92)
        records.append({
            "image_id": entry["image_id"], "file": f"images/{entry['image_id']}.jpg", "category": entry["category"],
            "attributes": entry.get("attributes", {}), "caption": entry.get("caption", ""), "checked": bool(entry.get("checked", False)),
            "source": {"title": c["title"], "page_url": c["page_url"], "author": c["author"], "license": c["license"], "license_url": c["license_url"],
                       "original_size": [c["width"], c["height"]], "crop_shift": float(entry.get("shift", 0.0))},
        })
        name = c["title"].removeprefix("File:")
        license_text = f"[{c['license']}]({c['license_url']})" if c["license_url"] else c["license"]
        attribution.append(f"| `{entry['image_id']}` | [{name}]({c['page_url']}) | {c['author'] or 'unknown'} | {license_text} |")
    (out / "metadata.json").write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "ATTRIBUTION.md").write_text("\n".join(attribution) + "\n", encoding="utf-8")
    print(f"{len(records)} photos written to {out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("candidates")
    p.add_argument("--out", required=True)
    p.add_argument("--per-category", type=int, default=40)
    p.add_argument("--categories", nargs="*")
    p.add_argument("--pause", type=float, default=1.5)
    p.set_defaults(func=cmd_candidates)
    p = sub.add_parser("contact")
    p.add_argument("--candidates", required=True)
    p.set_defaults(func=cmd_contact)
    p = sub.add_parser("build")
    p.add_argument("--candidates", required=True)
    p.add_argument("--selection", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pause", type=float, default=1.5)
    p.set_defaults(func=cmd_build)
    parser.add_argument("--contact", help="URL or email for the User-Agent header (Wikimedia robot policy)")
    args = parser.parse_args(argv)
    global _contact
    if args.contact:
        _contact = args.contact
    else:
        print("note: no --contact given; Wikimedia may refuse the downloads (HTTP 429, robot policy)")
    args.func(args)


if __name__ == "__main__":
    main()
