"""Download the released GPU-SDF meshes and the MonoSDF Replica ground truth.

usage: python fetch_data.py <data directory>

The MonoSDF archive Replica.tar has 2.9 GB, mostly images. Only the ground-truth
meshes, camera files and trajectories (0.27 GB) are read, with HTTP range requests.
The data come from the Replica dataset. Its research terms allow non-commercial research and
education only: https://github.com/facebookresearch/Replica-Dataset/blob/main/LICENSE
"""
import hashlib
import http.client
import json
import sys
import time
from pathlib import Path

TAR_HOST = "s3.eu-central-1.amazonaws.com"
TAR_PATH = "/avg-projects/monosdf/data/Replica.tar"
DRIVE_HOST = "drive.usercontent.google.com"

# name, offset in Replica.tar, size
TAR_FILES = [
    ("Replica/cull_GTmesh/office0.ply", 2379571200, 22569023),
    ("Replica/cull_GTmesh/office1.ply", 2493403648, 16146939),
    ("Replica/cull_GTmesh/office2.ply", 2431549952, 35023210),
    ("Replica/cull_GTmesh/office3.ply", 2509551104, 49542074),
    ("Replica/cull_GTmesh/office4.ply", 2338016256, 41554370),
    ("Replica/cull_GTmesh/room0.ply", 2298089472, 39926194),
    ("Replica/cull_GTmesh/room1.ply", 2466573824, 26829252),
    ("Replica/cull_GTmesh/room2.ply", 2402141184, 29408004),
    ("Replica/scan1/cameras.npz", 2838435840, 70382),
    ("Replica/scan1/meta_data.json", 2887845888, 161905),
    ("Replica/scan1/traj.txt", 2851266048, 811033),
    ("Replica/scan2/cameras.npz", 1258365440, 70382),
    ("Replica/scan2/meta_data.json", 1307347968, 161811),
    ("Replica/scan2/traj.txt", 1271166976, 812840),
    ("Replica/scan3/cameras.npz", 1916306944, 70382),
    ("Replica/scan3/meta_data.json", 1965381632, 161698),
    ("Replica/scan3/traj.txt", 1929149440, 813670),
    ("Replica/scan4/cameras.npz", 2245886976, 70382),
    ("Replica/scan4/meta_data.json", 2294733312, 161702),
    ("Replica/scan4/traj.txt", 2258629632, 812289),
    ("Replica/scan5/cameras.npz", 275515904, 70382),
    ("Replica/scan5/meta_data.json", 324354048, 161655),
    ("Replica/scan5/traj.txt", 288324096, 809752),
    ("Replica/scan6/cameras.npz", 1586963456, 70382),
    ("Replica/scan6/meta_data.json", 1635800576, 161727),
    ("Replica/scan6/traj.txt", 1599841792, 812015),
    ("Replica/scan7/cameras.npz", 929235968, 70382),
    ("Replica/scan7/meta_data.json", 978285568, 161705),
    ("Replica/scan7/traj.txt", 941976576, 813739),
    ("Replica/scan8/cameras.npz", 600150016, 70382),
    ("Replica/scan8/meta_data.json", 648296960, 161674),
    ("Replica/scan8/traj.txt", 612802048, 810119),
]

# Google Drive folder linked in the README, subfolder "replica" ("scan<N> new.ply")
MESHES = {
    "scan1": ("1s8ZpggS0MpDOGsExRQiTOnGatxtlac2E", 26320238),
    "scan2": ("1VIgoaeN8WRrvDtE_ytFWJ-B-jTTtaFfv", 24285884),
    "scan3": ("1c1pC5Yxd6S1dWSiyrfhBoEjzaEXo-3wu", 25753044),
    "scan4": ("1TlVB9a84cK_cZTt90EQ3egvVb-9Ji1r2", 38215233),
    "scan5": ("1sTaBCkEUc0TlvoA6McOy4OtMeHHbChJh", 30292964),
    "scan6": ("16B3Ycv9OgToSlR8LU4bt3IzBQl__eATP", 22720192),
    "scan7": ("13vF-jVgRTcj1iGZDICvYJv5UPkoQ30Ld", 24156688),
    "scan8": ("1CveivHDSPcM44Xr5STSaalh2ZQWD2oDG", 35787458),
}


def get(host, path, target, size, offset=None):
    """Download one file; resume a partial one and retry lost connections."""
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(8):
        have = target.stat().st_size if target.exists() else 0
        if have == size:
            return
        if have > size:
            target.unlink()
            have = 0
        first = have + (offset or 0)
        last = size + (offset or 0) - 1
        conn = http.client.HTTPSConnection(host, timeout=60)
        try:
            conn.request("GET", path, headers={"Range": f"bytes={first}-{last}"})
            reply = conn.getresponse()
            if reply.status in (401, 403, 404, 429):
                sys.exit(f"{host} answered {reply.status} for {target.name}: stop")
            if reply.status != 206:
                raise OSError(f"HTTP {reply.status}")
            with open(target, "ab") as out:
                while True:
                    block = reply.read(1 << 20)
                    if not block:
                        break
                    out.write(block)
        except (OSError, http.client.HTTPException) as error:
            print(f"  {target.name}: {error}, retry {attempt + 1}")
            time.sleep(2 + 2 * attempt)
        finally:
            conn.close()
    if not target.exists() or target.stat().st_size != size:
        sys.exit(f"could not download {target.name}")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1])
    print("Replica data: non-commercial research and education only, see "
          "https://github.com/facebookresearch/Replica-Dataset/blob/main/LICENSE")
    sums = json.loads(Path(__file__).with_name("sha256.json").read_text())
    jobs = [(root / name, TAR_HOST, TAR_PATH, size, offset) for name, offset, size in TAR_FILES]
    for scan, (file_id, size) in MESHES.items():
        path = f"/download?id={file_id}&export=download&confirm=t"
        jobs.append((root / "meshes" / f"{scan}.ply", DRIVE_HOST, path, size, None))
    for target, host, path, size, offset in jobs:
        get(host, path, target, size, offset)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        name = str(target.relative_to(root))
        if sums.get(name) != digest:
            sys.exit(f"checksum of {name} differs: {digest}")
        print(f"ok {name}")


if __name__ == "__main__":
    main()
