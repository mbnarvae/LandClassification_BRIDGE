"""Download NASA airborne data (UAVSAR from ASF, AVIRIS from ORNL DAAC / CMR) for an AOI into Google Drive.

Search is public; downloading needs a free NASA Earthdata login (https://urs.earthdata.nasa.gov), with the
"Alaska Satellite Facility Data Access" and "ORNL DAAC" applications approved in your Earthdata profile.

Credentials are taken from (first hit wins): env EARTHDATA_USERNAME / EARTHDATA_PASSWORD, Colab secrets of the
same names, ~/.netrc (machine urs.earthdata.nasa.gov), or an interactive prompt.

Examples
--------
# 1. See what exists and how big it is (no login, nothing downloaded):
python scripts/download_airborne.py --bbox -78.35 -0.65 -78.0 -0.35 --dry-run

# 2. Colab → Drive: UAVSAR PolSAR ground-projected backscatter (HH, HV, VV) + annotation/DEM/incidence:
python scripts/download_airborne.py --bbox -78.35 -0.65 -78.0 -0.35 \
    --out /content/drive/MyDrive/BRIDGE_colab/airborne --tmp /content/dl_tmp --max-gb 40

# AOI can also be a site config (configs/sites/<id>.yaml) or a vector file (needs geopandas):
python scripts/download_airborne.py --site paramo_ec --dry-run
python scripts/download_airborne.py --shape ~/data/rectangles_landuse/rectangle_antisana.shp --dry-run

Files land as <out>/uavsar/<scene>/<file> and <out>/aviris/<collection>/<file>, plus <out>/manifest.csv.
Re-running skips files already complete on Drive, so it is safe to resume after a Colab disconnect.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import getpass
import hashlib
import json
import netrc
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

ASF_API = "https://api.daac.asf.alaska.edu/services/search/param"
CMR_API = "https://cmr.earthdata.nasa.gov/search"
URS_HOST = "urs.earthdata.nasa.gov"

# Which files of each UAVSAR product to keep. GRD = ground-projected (map geometry, ~6 m); MLC = slant range.
# A full PolSAR scene is ~9 GB; "grd-diag" is ~4.5 GB and is what land-cover work normally needs.
UAVSAR_PRESETS: dict[str, dict[str, list[str]]] = {
    "grd-diag": {
        "POLSAR": ["*HHHH_*.grd", "*HVHV_*.grd", "*VVVV_*.grd", "*.ann", "*.hgt", "*.inc"],
        "RPI": ["*.amp1.grd", "*.amp2.grd", "*.cor.grd", "*.hgt.grd", "*.ann"],
    },
    "grd-all": {"POLSAR": ["*.grd", "*.ann", "*.hgt", "*.inc", "*.slope"], "RPI": ["*.grd", "*.ann"]},
    "mlc": {"POLSAR": ["*.mlc", "*.ann", "*.kmz"], "RPI": ["*.ann", "*.kmz"]},
    "preview": {"POLSAR": ["*.ann", "*.kmz", "*.gif"], "RPI": ["*.ann", "*.kmz"]},
    "all": {"POLSAR": ["*"], "RPI": ["*"]},
}


@dataclass
class FileItem:
    sensor: str
    group: str  # UAVSAR scene name or AVIRIS collection
    product: str  # processing level / collection short name
    date: str
    name: str
    url: str
    size: int | None
    md5: str | None
    region: str = ""


# --------------------------------------------------------------------------- AOI
# Rough country boxes (mainland, lon/lat). Boxes overlap neighbours; files are de-duplicated by URL.
REGIONS: dict[str, tuple[float, float, float, float]] = {
    "ecuador": (-81.1, -5.0, -75.2, 1.5),
    "colombia": (-79.1, -4.3, -66.8, 12.5),
    "peru": (-81.4, -18.4, -68.6, 0.0),
    "bolivia": (-69.7, -22.9, -57.4, -9.6),
    "venezuela": (-73.4, 0.6, -59.8, 12.2),
}


def resolve_bboxes(args) -> list[tuple[str, tuple[float, float, float, float]]]:
    if args.region:
        return [(r, REGIONS[r]) for r in args.region]
    return [("aoi", resolve_bbox(args))]


def resolve_bbox(args) -> tuple[float, float, float, float]:
    if args.bbox:
        return tuple(args.bbox)
    if args.site:
        import yaml

        cfg = Path(__file__).resolve().parents[1] / "configs" / "sites" / f"{args.site}.yaml"
        return tuple(float(v) for v in yaml.safe_load(cfg.read_text())["bbox"])
    import geopandas as gpd  # lazy: optional heavy dep

    return tuple(
        float(v) for v in gpd.read_file(Path(args.shape).expanduser()).to_crs(4326).total_bounds
    )


def bbox_wkt(b) -> str:
    x0, y0, x1, y1 = b
    return f"POLYGON(({x0} {y0},{x1} {y0},{x1} {y1},{x0} {y1},{x0} {y0}))"


# --------------------------------------------------------------------------- search
def search_uavsar(bbox, start, end, levels, preset, extra_patterns) -> list[FileItem]:
    params = {
        "platform": "UAVSAR",
        "intersectsWith": bbox_wkt(bbox),
        "output": "geojson",
        "processingLevel": ",".join(levels),
    }
    if start:
        params["start"] = start
    if end:
        params["end"] = end
    r = requests.get(ASF_API, params=params, timeout=120)
    r.raise_for_status()
    out: list[FileItem] = []
    for feat in r.json().get("features", []):
        p = feat["properties"]
        level = p["processingLevel"]
        pats = extra_patterns or UAVSAR_PRESETS[preset].get(level, ["*"])
        sizes, md5s = p.get("bytes") or {}, p.get("md5sum") or {}
        for url in [p["url"], *(p.get("additionalUrls") or [])]:
            name = url.rsplit("/", 1)[-1]
            if name.endswith("-END") or not any(fnmatch.fnmatch(name, pat) for pat in pats):
                continue
            size = (sizes.get(name) or {}).get("bytes")
            out.append(
                FileItem(
                    "uavsar",
                    p["sceneName"],
                    level,
                    p["startTime"][:10],
                    name,
                    url,
                    size or None,
                    md5s.get(name),
                )
            )
    return out


def aviris_collections(name_filter: str) -> list[str]:
    """All CMR collections whose title mentions AVIRIS (Classic, NG, AVIRIS-3), excluding index products."""
    names: set[str] = set()
    for kw in ("AVIRIS", "AVIRIS-NG", "AVIRIS-3"):
        r = requests.get(
            f"{CMR_API}/collections.json", params={"keyword": kw, "page_size": 200}, timeout=60
        )
        r.raise_for_status()
        for e in r.json()["feed"]["entry"]:
            if "AVIRIS" in e["title"].upper() and "Locator" not in e["short_name"]:
                names.add(e["short_name"])
    return sorted(n for n in names if fnmatch.fnmatch(n.lower(), name_filter.lower()))


def search_aviris(bbox, start, end, name_filter) -> list[FileItem]:
    out: list[FileItem] = []
    temporal = f"{start or '1987-01-01'}T00:00:00Z,{end or '2100-01-01'}T23:59:59Z"
    for sn in aviris_collections(name_filter):
        page = 1
        while True:
            r = requests.get(
                f"{CMR_API}/granules.json",
                timeout=120,
                params={
                    "short_name": sn,
                    "bounding_box": ",".join(map(str, bbox)),
                    "temporal": temporal,
                    "page_size": 200,
                    "page_num": page,
                },
            )
            r.raise_for_status()
            entries = r.json()["feed"]["entry"]
            for g in entries:
                links = [
                    lk["href"]
                    for lk in g.get("links", [])
                    if lk.get("rel", "").endswith("/data#") and lk["href"].startswith("https")
                ]
                mb = g.get("granule_size")
                for url in links:
                    out.append(
                        FileItem(
                            "aviris",
                            sn,
                            sn,
                            (g.get("time_start") or "")[:10],
                            url.rsplit("/", 1)[-1],
                            url,
                            int(float(mb) * 1e6) if mb and len(links) == 1 else None,
                            None,
                        )
                    )
            if len(entries) < 200:
                break
            page += 1
    return out


# --------------------------------------------------------------------------- auth + download
def earthdata_credentials() -> tuple[str, str]:
    user, pw = os.environ.get("EARTHDATA_USERNAME"), os.environ.get("EARTHDATA_PASSWORD")
    if not (user and pw):
        try:
            from google.colab import userdata  # type: ignore

            user, pw = userdata.get("EARTHDATA_USERNAME"), userdata.get("EARTHDATA_PASSWORD")
        except Exception:
            pass
    if not (user and pw):
        try:
            auth = netrc.netrc().authenticators(URS_HOST)
            if auth:
                user, pw = auth[0], auth[2]
        except (FileNotFoundError, netrc.NetrcParseError):
            pass
    if not (user and pw):
        user = input("Earthdata username: ")
        pw = getpass.getpass("Earthdata password: ")
    return user, pw


class EarthdataSession(requests.Session):
    """Keep the Authorization header only on redirects to/from the Earthdata login host."""

    def __init__(self, user: str, pw: str):
        super().__init__()
        self.auth = (user, pw)
        self.headers["User-Agent"] = "bridge-lc-airborne-downloader"

    def rebuild_auth(self, prepared_request, response):
        headers = prepared_request.headers
        old = requests.utils.urlparse(response.request.url).hostname
        new = requests.utils.urlparse(prepared_request.url).hostname
        if "Authorization" in headers and old != new and URS_HOST not in (old, new):
            del headers["Authorization"]


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(sess: requests.Session, it: FileItem, dest: Path, tmp_dir: Path, retries: int = 5) -> str:
    if dest.exists() and (it.size is None or dest.stat().st_size == it.size):
        return "skip"
    part = tmp_dir / it.group / (it.name + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with sess.get(it.url, stream=True, timeout=(30, 300), headers=headers) as r:
                if r.status_code == 401:
                    sys.exit(
                        "401 Unauthorized: check Earthdata credentials and that the ASF / ORNL DAAC apps "
                        "are approved in your Earthdata profile."
                    )
                if r.status_code == 416:  # already complete
                    break
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                total = int(r.headers.get("Content-Length", 0)) + (have if mode == "ab" else 0)
                done, t0, last = (have if mode == "ab" else 0), time.time(), 0.0
                with part.open(mode) as f:
                    for chunk in r.iter_content(8 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 5:
                            last = time.time()
                            rate = (done - have) / max(last - t0, 1e-6) / 1e6
                            pct = f"{100 * done / total:5.1f}%" if total else ""
                            print(
                                f"\r    {it.name}: {done / 1e9:.2f} GB {pct} {rate:.1f} MB/s",
                                end="",
                                flush=True,
                            )
            break
        except (
            requests.ConnectionError,
            requests.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ) as e:
            print(f"\n    retry {attempt}/{retries} after {type(e).__name__}")
            time.sleep(min(60, 5 * attempt))
    else:
        return "failed"
    print()
    if it.size and part.stat().st_size != it.size:
        return f"size mismatch ({part.stat().st_size} != {it.size})"
    if it.md5 and md5_of(part) != it.md5:
        part.unlink()
        return "md5 mismatch (deleted, re-run to retry)"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(part), dest)  # copy to Drive only once complete → no half-files on Drive
    return "ok"


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    aoi = ap.add_mutually_exclusive_group(required=True)
    aoi.add_argument("--bbox", nargs=4, type=float, metavar=("MINLON", "MINLAT", "MAXLON", "MAXLAT"))
    aoi.add_argument("--site", help="id of configs/sites/<id>.yaml")
    aoi.add_argument("--shape", help="vector file (shp/gpkg/geojson); its bounds are used")
    aoi.add_argument("--region", nargs="+", choices=sorted(REGIONS), help="one or more country boxes")
    ap.add_argument("--sensors", nargs="+", default=["uavsar", "aviris"], choices=["uavsar", "aviris"])
    ap.add_argument("--start", help="YYYY-MM-DD")
    ap.add_argument("--end", help="YYYY-MM-DD")
    ap.add_argument(
        "--uavsar-levels", nargs="+", default=["POLSAR"], help="POLSAR and/or RPI (interferograms)"
    )
    ap.add_argument("--uavsar-preset", default="grd-diag", choices=sorted(UAVSAR_PRESETS))
    ap.add_argument(
        "--uavsar-files",
        nargs="+",
        help="glob patterns overriding the preset, e.g. '*HVHV*.grd' '*.ann'",
    )
    ap.add_argument(
        "--scenes", nargs="+", help="only these scene names (globs ok), e.g. 'EcuVol_12203_15024*'"
    )
    ap.add_argument(
        "--aviris-collections", default="*", help="glob on CMR short name, e.g. '*L2*Reflectance*'"
    )
    ap.add_argument("--out", default="/content/drive/MyDrive/BRIDGE_colab/airborne")
    ap.add_argument(
        "--tmp", default=None, help="local scratch for partial files (default: <out>/.partial)"
    )
    ap.add_argument(
        "--max-gb", type=float, default=None, help="refuse to start if the selection is bigger"
    )
    ap.add_argument(
        "--stop-after-gb",
        type=float,
        default=None,
        help="stop cleanly after this many GB were newly downloaded in this run (Drive caps uploads at "
        "~750 GB/day; Colab sessions time out). Re-run the same command to continue.",
    )
    ap.add_argument("--dry-run", action="store_true", help="search and list only")
    args = ap.parse_args()

    items: list[FileItem] = []
    seen: set[str] = set()
    for region, bbox in resolve_bboxes(args):
        print(f"[{region}] bbox (lon/lat): {bbox}")
        found: list[FileItem] = []
        if "uavsar" in args.sensors:
            u = search_uavsar(
                bbox, args.start, args.end, args.uavsar_levels, args.uavsar_preset, args.uavsar_files
            )
            print(f"  UAVSAR: {len({i.group for i in u})} scenes, {len(u)} files selected")
            found += u
        if "aviris" in args.sensors:
            av = search_aviris(bbox, args.start, args.end, args.aviris_collections)
            print(f"  AVIRIS: {len(av)} files" + ("" if av else " (no AVIRIS flights over this box)"))
            found += av
        for it in found:
            if it.url not in seen:
                seen.add(it.url)
                it.region = region
                items.append(it)
    if args.scenes:
        items = [i for i in items if any(fnmatch.fnmatch(i.group, s) for s in args.scenes)]

    total = sum(i.size or 0 for i in items)
    for g in sorted(
        {(i.sensor, i.group, i.date, i.product, i.region) for i in items},
        key=lambda t: (t[4], t[0], t[2], t[1]),
    ):
        gb = sum(i.size or 0 for i in items if i.group == g[1]) / 1e9
        print(f"  {g[4]:9} {g[0]:6} {g[2]}  {g[3]:7} {g[1]}  {gb:6.2f} GB")
    print(
        f"Total: {len(items)} files, {total / 1e9:.2f} GB (sizes unknown for "
        f"{sum(i.size is None for i in items)} files)"
    )

    out = Path(args.out).expanduser()
    if args.dry_run or not items:
        if items:
            out.mkdir(parents=True, exist_ok=True)
            (out / "search_dryrun.json").write_text(json.dumps([asdict(i) for i in items], indent=1))
            print(f"Listing written to {out / 'search_dryrun.json'}")
        return
    if args.max_gb is not None and total / 1e9 > args.max_gb:
        sys.exit(
            f"Selection is {total / 1e9:.1f} GB > --max-gb {args.max_gb}. Narrow it with --scenes, "
            "--start/--end or --uavsar-preset, or raise --max-gb."
        )
    free = shutil.disk_usage(out if out.exists() else out.parent).free
    if total > free:
        print(f"WARNING: only {free / 1e9:.1f} GB free at {out}")

    sess = EarthdataSession(*earthdata_credentials())
    tmp_dir = Path(args.tmp).expanduser() if args.tmp else out / ".partial"
    manifest = out / "manifest.csv"
    out.mkdir(parents=True, exist_ok=True)
    new = not manifest.exists()
    with manifest.open("a", newline="") as mf:
        w = csv.DictWriter(mf, fieldnames=[*asdict(items[0]).keys(), "path", "status"])
        if new:
            w.writeheader()
        session_bytes, stopped = 0, False
        for k, it in enumerate(items, 1):
            dest = out / it.sensor / it.group / it.name
            if dest.exists() and (it.size is None or dest.stat().st_size == it.size):
                continue  # already on Drive
            if args.stop_after_gb is not None and session_bytes / 1e9 >= args.stop_after_gb:
                stopped = True
                break
            print(f"[{k}/{len(items)}] {it.region} {it.group}/{it.name} ({(it.size or 0) / 1e9:.2f} GB)")
            status = download(sess, it, dest, tmp_dir)
            print(f"    -> {status}")
            w.writerow({**asdict(it), "path": str(dest), "status": status})
            mf.flush()
            if status == "ok":
                session_bytes += dest.stat().st_size
    done = sum(
        1
        for it in items
        if (d := out / it.sensor / it.group / it.name).exists()
        and (it.size is None or d.stat().st_size == it.size)
    )
    print(
        f"This run: {session_bytes / 1e9:.1f} GB. Complete on disk: {done}/{len(items)} files under {out}"
    )
    if stopped:
        print("Stopped at --stop-after-gb. Re-run the same command (e.g. tomorrow) to continue.")
    print(f"Log: {manifest}")


if __name__ == "__main__":
    main()
