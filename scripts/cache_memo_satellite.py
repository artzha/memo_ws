#!/usr/bin/env python3
"""Predownload/resume MEMO satellite coverage; live rendering stays cache-only.

Central Austin: downtown, UT, Hyde Park, Mueller, Zilker and adjacent areas.
    scripts/cache_memo_satellite.py --austin --workers 24
    scripts/cache_memo_satellite.py --central-austin --workers 24
Or give latitude longitude --radius-m R, or --bounds WEST SOUTH EAST NORTH.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / 'src/memo'))
os.environ.setdefault('MEMO_WORK_DIR', str(WS / 'data'))
CENTRAL_AUSTIN = (-97.80, 30.235, -97.68, 30.35)
AUSTIN = (-98.05, 30.05, -97.45, 30.60)


def main(argv=None):
    import cv2
    import numpy as np
    from memo.datagen import satellite

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('latitude', type=float, nargs='?')
    parser.add_argument('longitude', type=float, nargs='?')
    region = parser.add_mutually_exclusive_group()
    region.add_argument('--central-austin', action='store_true')
    region.add_argument('--austin', action='store_true')
    region.add_argument('--bounds', type=float, nargs=4, metavar=('WEST', 'SOUTH', 'EAST', 'NORTH'))
    parser.add_argument('--zoom', type=int, help='17 by default for --austin; 19 otherwise')
    parser.add_argument('--radius-m', type=float, default=150.)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args(argv)
    if args.zoom is None:
        args.zoom = 17 if args.austin else 19
    bounds = AUSTIN if args.austin else CENTRAL_AUSTIN if args.central_austin else args.bounds
    if not 0 <= args.zoom <= 19:
        parser.error("zoom must be between 0 and 19")
    if args.workers < 1:
        parser.error('workers must be positive')
    if bounds:
        if args.latitude is not None or args.longitude is not None:
            parser.error('coordinates and a region cannot be combined')
        west, south, east, north = bounds
        if not (-180 <= west < east <= 180 and -85 < south < north < 85):
            parser.error('bounds must be WEST SOUTH EAST NORTH in degrees')
        pixels = satellite.world_px(np.array([[south, west], [north, east]]), args.zoom)
        lo = np.floor(pixels.min(0) / satellite.TILE).astype(int)
        hi = np.floor(pixels.max(0) / satellite.TILE).astype(int)
    else:
        if (args.latitude is None or args.longitude is None or not
                (-85 < args.latitude < 85 and -180 <= args.longitude <= 180 and args.radius_m > 0)):
            parser.error('provide a region or latitude longitude with a positive radius')
        centre = satellite.world_px(np.array([args.latitude, args.longitude]), args.zoom)
        pad = 1.5 * args.radius_m / satellite.metres_per_px(args.latitude, args.zoom)
        lo = np.floor((centre - pad) / satellite.TILE).astype(int)
        hi = np.floor((centre + pad) / satellite.TILE).astype(int)
    coords = [(x, y) for x in range(lo[0], hi[0]+1) for y in range(lo[1], hi[1]+1)]
    cache = satellite.cache_dir()
    region_name = 'austin' if args.austin else 'central_austin' if args.central_austin else 'coverage'
    manifest = cache / f'{region_name}_z{args.zoom}.json'
    print(f'Caching/verifying {len(coords)} zoom-{args.zoom} tiles in {cache}', flush=True)
    if bounds:
        print(f'Coverage WEST SOUTH EAST NORTH: {list(bounds)}', flush=True)

    def valid(path):
        image = cv2.imread(str(path)) if path.is_file() else None
        return image is not None and image.shape == (satellite.TILE, satellite.TILE, 3)

    def fetch(coord):
        path = cache / f'{args.zoom}/{coord[0]}/{coord[1]}.jpg'
        for attempt in range(3):
            if valid(path):
                return coord, True
            if path.exists():  # Repair corrupt/incomplete cache entries on resume.
                path.unlink()
            satellite.tile(*coord, z=args.zoom, cache_only=False)
            if valid(path):
                return coord, True
            time.sleep(.25 * (attempt + 1))
        return coord, False

    started = last_report = time.monotonic()
    available, failed = 0, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, coord) for coord in coords]
        for done, future in enumerate(as_completed(futures), 1):
            coord, ok = future.result()
            available += int(ok)
            if not ok:
                failed.append(coord)
            now = time.monotonic()
            if now - last_report >= 10 or done == len(coords):
                print(f'{done}/{len(coords)} checked; available={available}, failed={len(failed)}, elapsed={now-started:.0f}s', flush=True)
                last_report = now
    cache.mkdir(parents=True, exist_ok=True)
    report = dict(zoom=args.zoom, bounds=list(bounds) if bounds else None,
                  tile_min=lo.tolist(), tile_max=hi.tolist(), expected=len(coords),
                  available=available, failed=failed, complete=not failed,
                  verified_at=datetime.now(timezone.utc).isoformat())
    temp = manifest.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2) + '\n')
    temp.replace(manifest)
    print(f'Coverage manifest: {manifest}; complete={not failed}', flush=True)
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
