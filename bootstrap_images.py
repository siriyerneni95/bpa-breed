#!/usr/bin/env python3
"""
Bootstrap Indian cattle & buffalo breed images from Wikimedia Commons.

- Uses Commons category seeds from 'breed_commons_seeds.json'
- Filters to permissive licenses (CC BY/CC BY-SA/CC0/Public Domain)
- Saves JPEG/PNG images into data/images/<Breed>/
- Skips known low-res or tiny thumbnails

USAGE:
    python bootstrap_images.py --root "<PATH TO bpa-breed-prototype>" --per_breed 80

REQUIRES:
    pip install requests tqdm pillow

NOTES:
    • This is only a starter dataset. Review and relabel carefully.
    • Verify licenses for your specific use. Keep attribution CSV this script writes.
"""
import os, sys, json, time, argparse, hashlib, re
from urllib.parse import quote
import requests
from tqdm import tqdm
from PIL import Image
from io import BytesIO
from pathlib import Path

COMMONS_API = "https://commons.wikimedia.org/w/api.php"

# Acceptable license keywords (from extmetadata fields)
LICENSE_WHITELIST = {
    "cc-by", "cc-by-sa", "cc0", "public domain", "pd"
}

HEADERS = {"User-Agent": "BPA-Breed-Bootstrap/1.0 (research prototype)"}

def read_seeds(seeds_file):
    with open(seeds_file, "r", encoding="utf-8") as f:
        return json.load(f)

def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)

def license_ok(meta: dict) -> bool:
    # extmetadata fields may include LicenseShortName, UsageTerms, LicenseUrl
    fields = []
    for k in ("LicenseShortName","UsageTerms","LicenseUrl"):
        v = meta.get(k, {}).get("value", "") if isinstance(meta.get(k), dict) else meta.get(k, "")
        if isinstance(v, str):
            fields.append(v.lower())
    combo = " ".join(fields)
    for kw in LICENSE_WHITELIST:
        if kw in combo:
            return True
    return False

def pick_largest_thumb(imageinfo: dict):
    # Prefer originalurl if available, else highest-res thumb
    url = imageinfo.get("url") or imageinfo.get("descriptionurl")
    if imageinfo.get("thumburl") and imageinfo.get("thumbwidth",0) >= imageinfo.get("width",0):
        url = imageinfo["thumburl"]
    return url

def fetch_category_members(category, limit=200):
    """Get files in a Commons category (non-recursive)."""
    cmcontinue = None
    files = []
    while True:
        params = {
            "action":"query","format":"json",
            "list":"categorymembers","cmtitle":f"Category:{category}",
            "cmtype":"file","cmlimit": min(limit, 200)
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        r = requests.get(COMMONS_API, params=params, headers=HEADERS, timeout=30)
        r.raise_for_status()
        data = r.json()
        files.extend(data.get("query",{}).get("categorymembers",[]))
        cmcontinue = data.get("continue",{}).get("cmcontinue")
        if not cmcontinue or len(files) >= limit:
            break
    return files[:limit]

def fetch_imageinfo(titles):
    """Fetch imageinfo & extmetadata for a list of file titles."""
    # titles must be pipe-separated
    params = {
        "action":"query","format":"json",
        "prop":"imageinfo",
        "iiprop":"url|size|mime|extmetadata",
        "titles":"|".join(titles)
    }
    r = requests.get(COMMONS_API, params=params, headers=HEADERS, timeout=60)
    r.raise_for_status()
    pages = r.json().get("query",{}).get("pages",{})
    out = []
    for _, page in pages.items():
        if "imageinfo" in page:
            info = page["imageinfo"][0]
            info["_title"] = page.get("title")
            out.append(info)
    return out

def sanitize_filename(name):
    name = re.sub(r"[^\w\-.]+","_", name.strip())
    return name[:120]

def download_image(url, out_path):
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    img = Image.open(BytesIO(r.content)).convert("RGB")
    # skip tiny
    if img.width < 256 or img.height < 256:
        return False, (img.width, img.height)
    img.save(out_path, format="JPEG", quality=92)
    return True, (img.width, img.height)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Path to bpa-breed-prototype root")
    ap.add_argument("--seeds", default="breed_commons_seeds.json")
    ap.add_argument("--per_breed", type=int, default=60)
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    seeds_file = Path(args.seeds).expanduser().resolve() if os.path.exists(args.seeds) else Path(__file__).with_name("breed_commons_seeds.json")

    seeds = read_seeds(seeds_file)

    images_root = root / "data" / "images"
    ensure_dir(images_root)

    # Attribution log
    attr_path = images_root / "ATTRIBUTION_LOG.csv"
    if not attr_path.exists():
        with open(attr_path, "w", encoding="utf-8") as f:
            f.write("breed,file_name,source_title,source_url,license\n")

    for breed, cat in seeds.items():
        breed_dir = images_root / breed
        ensure_dir(breed_dir)
        print(f"\n== {breed}  (Category: {cat}) ==")
        members = fetch_category_members(cat, limit=args.per_breed*2)  # fetch extra; we'll filter
        titles = [m["title"] for m in members]
        # batch in chunks of 40 to respect URL limits
        infos = []
        for i in range(0, len(titles), 40):
            infos.extend(fetch_imageinfo(titles[i:i+40]))
            time.sleep(0.5)
        kept = 0
        with open(attr_path, "a", encoding="utf-8") as log:
            for info in tqdm(infos, desc=f"Downloading {breed}"):
                meta = info.get("extmetadata", {})
                if not license_ok(meta):
                    continue
                url = info.get("url")
                if not url:
                    continue
                fname = sanitize_filename(info.get("_title","image")) + ".jpg"
                out_path = breed_dir / fname
                if out_path.exists():
                    continue
                try:
                    ok, wh = download_image(url, out_path)
                    if not ok:
                        continue
                    # attribution details
                    lic = meta.get("LicenseShortName",{}).get("value") or meta.get("UsageTerms",{}).get("value","")
                    srcurl = meta.get("AttributionRequiredUrl",{}).get("value") or info.get("descriptionurl","")
                    log.write(f"{breed},{fname},{info.get('_title','')},{srcurl},{lic}\n")
                    kept += 1
                except Exception as e:
                    continue
                if kept >= args.per_breed:
                    break
        print(f"Saved {kept} images for {breed}")

if __name__ == "__main__":
    main()
