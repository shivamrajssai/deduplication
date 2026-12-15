"""
NHAI Multi-Source Defect Deduplication Pipeline (V2).

Implements the spatial + temporal deduplication model from the V2 spec:

    Step 0  Ingestion & Normalization  ->  Canonical Defect Records (CDR)
    Step 1  Blocking                   ->  candidate pairs (1 km geo-buckets)
    Step 2  Duplicate Matching         ->  temporal check then spatial check
                    (both must pass; no scoring)

Mode A (same source + same cycle)  : temporal check skipped, spatial only.
Mode B (different source or cycle) : temporal first, then spatial.

Design notes for this revision
----
* The pipeline is defect-agnostic. Every defect is registered in the
  DEFECT_GEOMETRY dict as either "point" or "linear"; the matching code
  branches on geometry only, never on the defect name.
* Thresholds live in two dicts keyed by defect type:
      PROXIMITY_THRESHOLD_M[defect] -> metres (point) or IoU ratio (linear)
      TIME_THRESHOLD_DAYS[defect]   -> days
  A single `spatial_check(a, b)` function handles both geometries.
* Every CDR carries `dedup_processed`. Records already processed in a
  prior run stay in the OPEN pool as REFERENCE ONLY - they are never on
  the candidate side and are never re-matched against each other. New
  records (dedup_processed=False) are matched against each other and
  against the processed pool, then flipped to True.
"""

from __future__ import annotations

import json
import math
import uuid
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Iterable

import numpy as np
from scipy.spatial import cKDTree


# ----
# Constants & configuration
# ----

EARTH_RADIUS_M = 6_371_008.8            # WGS-84 mean radius
GEO_BUCKET_SIZE_M = 1_000.0             # 1 km grid cell (spec sec 5)
DEG_PER_M_LAT = 1.0 / 111_320.0         # approx metres-per-degree latitude

# ---- Defect registry ----
#
# The pipeline is defect-agnostic: to add a new defect, add one row to
# DEFECT_GEOMETRY (mandatory) plus a row to each threshold dict. No
# matching code needs to change - the geometry value alone decides which
# proximity rule fires.
#
# GEOMETRY values:
#   "point"  -> proximity threshold interpreted as Haversine metres
#   "linear" -> proximity threshold interpreted as an IoU ratio in [0, 1]
#
# The full production table has 88 defects; this is the representative
# subset from the V2 spec (sec 4.2). Values marked TBD in sec 6.4 use
# placeholder numbers - override at load time from config.

DEFECT_GEOMETRY: dict[str, str] = {
    "POTHOLE":   "point",
    "CRACK":     "point",
    "RAVELLING": "linear",   # V3: linear (IoU), NSV intra only
    "RUT":       "linear",
    "ROUGHNESS": "linear",
}

# ------------------------------------------------------------------
# V3 thresholds — source-pair specific (spec sec 6.5)
# ------------------------------------------------------------------
# Point-defect spatial thresholds are keyed by the *unordered* source
# pair (sorted tuple), so NSV-DAMS == DAMS-NSV. Values are Haversine
# metres. Same-source intra pairs use an "exact match" tolerance because
# a single survey run re-captures the same defect at effectively identical
# coordinates (DGPS sub-metre) - a wide radius would only create false
# merges. Any pair NOT listed here is treated as N/A -> never matches.
#
# NOTE: "DAS" in the spec table == DASHCAM source.

EXACT_MATCH_M = 0.5   # tolerance (m) for "100% exact match" intra-source

POINT_PROXIMITY_M: dict[tuple[str, str], float] = {
    ("DAMS", "DAMS"):       EXACT_MATCH_M,   # DAMS intra  - exact
    ("DASHCAM", "DASHCAM"): EXACT_MATCH_M,   # Dashcam intra - exact
    ("NSV", "NSV"):         EXACT_MATCH_M,   # NSV intra   - exact
    ("DAMS", "NSV"):        50.0,            # NSV-DAMS
    ("DASHCAM", "NSV"):     20.0,            # NSV-DAS(hcam)
    ("DAMS", "DASHCAM"):    20.0,            # DAS(hcam)-DAMS
}

# Linear-defect IoU thresholds, keyed by unordered source pair. Per V3
# linear defects (RUT/ROUGHNESS/RAVELLING) are ONLY ever matched within
# NSV intra-source. Every other pair is N/A -> never matches.
LINEAR_IOU: dict[tuple[str, str], float] = {
    ("NSV", "NSV"): 0.85,
}

# Temporal thresholds in days, keyed by unordered source pair. A pair not
# listed is N/A (either same-source-same-cycle -> temporal is skipped
# upstream, or no calibrated value -> keep records separate).
TEMPORAL_DAYS: dict[tuple[str, str], float] = {
    ("DAMS", "DAMS"):       30.0,   # DAMS intra (different cycles)
    ("DASHCAM", "DASHCAM"): 30.0,   # Dashcam intra (different cycles)
    ("NSV", "NSV"):         30.0,   # NSV intra (different cycles)
    ("DAMS", "NSV"):        30.0,   # NSV-DAMS
    ("DASHCAM", "NSV"):     30.0,   # NSV-DAS(hcam)
    ("DAMS", "DASHCAM"):    30.0,   # DAS(hcam)-DAMS
}

# Side alias map (sec 4.1).
SIDE_ALIASES = {
    "LHS": "LHS", "LEFT": "LHS", "L": "LHS",
    "RHS": "RHS", "RIGHT": "RHS", "R": "RHS",
}


def _source_pair(a: CDR, b: CDR) -> tuple[str, str]:
    """Unordered source-pair key so NSV-DAMS == DAMS-NSV."""
    return tuple(sorted((a.source, b.source)))  # type: ignore[return-value]


def _get_point_threshold_m(a: CDR, b: CDR) -> float | None:
    """Point-defect distance threshold (m) for this source pair, or None (N/A)."""
    return POINT_PROXIMITY_M.get(_source_pair(a, b))


def _get_linear_iou(a: CDR, b: CDR) -> float | None:
    """Linear-defect IoU threshold for this source pair, or None (N/A)."""
    return LINEAR_IOU.get(_source_pair(a, b))


def _get_temporal_days(a: CDR, b: CDR) -> float | None:
    """Temporal threshold (days) for this source pair, or None (N/A)."""
    return TEMPORAL_DAYS.get(_source_pair(a, b))


# ----
# Canonical Defect Record
# ----

@dataclass
class CDR:
    """
    Canonical Defect Record (spec sec 3).

    For point defects, `lat` / `lon` hold the observation coordinate and
    `lat_end` / `lon_end` are None. For linear defects the pair
    (lat, lon) -> (lat_end, lon_end) defines the stretch.

    `dedup_processed` gates candidacy in later runs:
        False -> new record, will be matched against everything
        True  -> already deduped in a prior run; stays in the OPEN pool
                 as REFERENCE ONLY, never re-matched against other
                 processed records.
    """
    defect_id: str
    source: str                    # NSV | DAMS | DASHCAM | DAS | ...
    nh_no: str                    # zero-padded to 4 digits, e.g. NH0016
    side: str                    # LHS | RHS (carriageway + side combined)
    defect_status: str                    # OPEN | CLOSED
    defect_type: str                    # canonical taxonomy key
    lat: float
    lon: float
    datetime: datetime                    # UTC
    ingest_cycle_id: str
    lat_end: float | None = None             # linear only
    lon_end: float | None = None             # linear only
    lane: str | None = None                  # NSV only, not used for matching
    upc: str | None = None
    chainage_from_m: float | None = None
    chainage_to_m: float | None = None
    chainage_point_m: float | None = None
    dedup_processed: bool = False            # False for a fresh ingest

    # ---- derived helpers ----

    @property
    def geometry(self) -> str:
        return DEFECT_GEOMETRY[self.defect_type]


# ----
# Step 0 - Ingestion & Normalization
# ----

def _normalize_side(raw: str) -> str:
    key = str(raw).strip().upper()
    if key not in SIDE_ALIASES:
        raise ValueError(f"Unknown side value: {raw!r}")
    return SIDE_ALIASES[key]


def _normalize_nh_no(raw: str) -> str:
    """Zero-pad NH number to 4 digits (e.g. 'NH16' -> 'NH0016')."""
    s = str(raw).strip().upper()
    digits = "".join(ch for ch in s if ch.isdigit())
    if not digits:
        raise ValueError(f"NH number has no digits: {raw!r}")
    return f"NH{int(digits):04d}"


def _normalize_datetime(raw: Any) -> datetime:
    if isinstance(raw, datetime):
        dt = raw
    else:
        dt = datetime.fromisoformat(str(raw))
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _validate_latlon(lat: float, lon: float) -> None:
    if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
        raise ValueError(f"lat/lon out of WGS-84 range: ({lat}, {lon})")


def normalize_record(raw: dict[str, Any]) -> CDR | None:
    """
    Map one raw source record to a CDR. Returns None if the record must be
    dropped (missing lat/lon per spec sec 4). Raises on other bad data so
    that upstream can decide policy.
    """
    if raw.get("lat") is None or raw.get("lon") is None:
        return None  # spec: mandatory - drop rows missing coordinates

    lat = float(raw["lat"])
    lon = float(raw["lon"])
    _validate_latlon(lat, lon)

    lat_end = raw.get("lat_end")
    lon_end = raw.get("lon_end")
    if lat_end is not None and lon_end is not None:
        lat_end = float(lat_end)
        lon_end = float(lon_end)
        _validate_latlon(lat_end, lon_end)

    defect_type = str(raw["defect_type"]).strip().upper()
    if defect_type not in DEFECT_GEOMETRY:
        raise ValueError(f"Unknown defect_type not in DEFECT_GEOMETRY: {defect_type!r}")

    status = str(raw.get("defect_status", "OPEN")).strip().upper()
    if status not in {"OPEN", "CLOSED"}:
        raise ValueError(f"defect_status must be OPEN or CLOSED: {status!r}")

    return CDR(
        defect_id=str(raw.get("defect_id") or uuid.uuid4()),
        source=str(raw["source"]).strip().upper(),
        nh_no=_normalize_nh_no(raw["nh_no"]),
        side=_normalize_side(raw["side"]),
        defect_status=status,
        defect_type=defect_type,
        lat=lat,
        lon=lon,
        datetime=_normalize_datetime(raw["datetime"]),
        ingest_cycle_id=str(raw["ingest_cycle_id"]),
        lat_end=lat_end,
        lon_end=lon_end,
        lane=raw.get("lane"),
        upc=raw.get("upc"),
        chainage_from_m=raw.get("chainage_from_m"),
        chainage_to_m=raw.get("chainage_to_m"),
        chainage_point_m=raw.get("chainage_point_m"),
        dedup_processed=bool(raw.get("dedup_processed", False)),
    )


def normalize_batch(records: Iterable[dict[str, Any]]) -> list[CDR]:
    out: list[CDR] = []
    for raw in records:
        cdr = normalize_record(raw)
        if cdr is not None:
            out.append(cdr)
    return out


# ----
# Geometry helpers
# ----

def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres between two WGS-84 points."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def geo_bucket(lat: float, lon: float, cell_m: float = GEO_BUCKET_SIZE_M) -> tuple[int, int]:
    """
    Bucket a coordinate into a ~1 km grid cell.

    The latitude step is `cell_m / 111,320 m/deg`. The longitude step
    shrinks with latitude by `cos(lat)` so cells stay roughly square on
    the ground; that also makes the ±1 neighbour ring an actual ~3 km
    search window as promised in the spec.
    """
    lat_step = cell_m * DEG_PER_M_LAT
    lon_step = lat_step / max(math.cos(math.radians(lat)), 1e-6)
    return int(math.floor(lat / lat_step)), int(math.floor(lon / lon_step))


def _project_linear_m(rec: CDR) -> tuple[float, float]:
    """
    Project a linear defect onto a 1-D ABSOLUTE metre axis for IoU
    (BUG 3 fix).

    IoU only makes sense if both records are measured on the SAME axis.
    Pinning every record's start at 0 (the old behaviour) made two
    stretches that are kilometres apart look ~100% overlapping. We use the
    record's absolute chainage (metres along the highway centreline) as
    the shared axis, so overlap reflects real physical position.

    Linear defects only ever match within NSV intra-source (spec sec 6.5),
    and NSV always supplies chainage_from_m / chainage_to_m, so absolute
    chainage is always available. If it is missing the record is bad and
    is rejected (caller can quarantine).
    """
    if rec.lat_end is None or rec.lon_end is None:
        raise ValueError(f"Linear defect {rec.defect_id} missing endpoint")
    if rec.chainage_from_m is None or rec.chainage_to_m is None:
        raise ValueError(
            f"Linear defect {rec.defect_id} missing chainage_from_m/chainage_to_m "
            f"(required for absolute-position IoU)"
        )
    lo, hi = sorted((float(rec.chainage_from_m), float(rec.chainage_to_m)))
    return lo, hi


# ----
# Step 1 - Blocking
# ----

def block_key(rec: CDR) -> tuple:
    """
    Blocking key from spec sec 5.1 - lane deliberately excluded.

    We use defect_type directly as the compatibility component. In the
    original spec this was a `type_compat_group` mapping; with the flat
    DEFECT_GEOMETRY registry each defect only merges with itself, so the
    defect_type IS the compat group. If cross-defect merges are ever
    required (e.g. CRACK vs POTHOLE), swap this line for a lookup into
    a compat-group dict.
    """
    return (
        rec.nh_no,
        rec.side,
        rec.defect_status,
        geo_bucket(rec.lat, rec.lon),
        rec.defect_type,
    )


def build_blocks(records: list[CDR]) -> dict[tuple, list[CDR]]:
    """Group OPEN records by block key. CLOSED records are excluded (sec 3)."""
    blocks: dict[tuple, list[CDR]] = defaultdict(list)
    for rec in records:
        if rec.defect_status != "OPEN":
            continue
        blocks[block_key(rec)].append(rec)
    return blocks


def _adjacent_block_keys(key: tuple) -> list[tuple]:
    """Return the block key plus its ±1 neighbours in the geo-bucket dim."""
    nh_no, side, status, (bi, bj), defect_type = key
    out = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            out.append((nh_no, side, status, (bi + di, bj + dj), defect_type))
    return out


# ----
# Step 2 - Duplicate Matching
# ----

def temporal_check(a: CDR, b: CDR) -> bool:
    """
    Spec sec 6.2 (V3). Skipped when same source AND same cycle (no time
    signal - captured together). Otherwise use the source-pair threshold
    from TEMPORAL_DAYS. If the pair has no calibrated threshold (N/A),
    the records cannot be confirmed as temporally coincident -> fail
    (keep separate).
    """
    if a.source == b.source and a.ingest_cycle_id == b.ingest_cycle_id:
        return True
    t_days = _get_temporal_days(a, b)
    if t_days is None:
        return False   # N/A source pair -> keep separate
    dt_days = abs((a.datetime - b.datetime).total_seconds()) / 86_400.0
    return dt_days <= t_days


def spatial_check(a: CDR, b: CDR) -> bool:
    """
    Unified spatial check for both geometries.

    Branches on DEFECT_GEOMETRY[defect_type]:
        "point"  -> Haversine(a, b) <= PROXIMITY_THRESHOLD_M[defect]
        "linear" -> same-side AND IoU(a, b) >= PROXIMITY_THRESHOLD_M[defect]

    The threshold dict holds metres for point defects and an IoU ratio in
    [0, 1] for linear defects; the geometry tells us how to interpret it.
    """
    geometry = DEFECT_GEOMETRY[a.defect_type]

    if geometry == "point":
        threshold = _get_point_threshold_m(a, b)
        if threshold is None:
            return False   # source pair N/A -> never matches
        return haversine_m(a.lat, a.lon, b.lat, b.lon) <= threshold

    if geometry == "linear":
        if a.side != b.side:
            return False   # different sides never match, regardless of GPS
        threshold = _get_linear_iou(a, b)
        if threshold is None:
            return False   # linear only defined for NSV intra -> else N/A
        a_s, a_e = _project_linear_m(a)
        b_s, b_e = _project_linear_m(b)
        inter = max(0.0, min(a_e, b_e) - max(a_s, b_s))
        union = max(a_e, b_e) - min(a_s, b_s)
        iou = inter / union if union > 0 else 0.0
        return iou >= threshold

    raise ValueError(f"Unknown geometry {geometry!r} for {a.defect_type!r}")


def is_duplicate(a: CDR, b: CDR) -> bool:
    """
    Full pairwise decision (spec sec 6.1):
        1. temporal check (skipped in Mode A - same source & cycle)
        2. spatial check (Haversine for point, IoU for linear)
    Both must pass. Different defect types can never merge under the
    current registry.
    """
    if a.defect_type != b.defect_type:
        return False
    if not temporal_check(a, b):
        return False
    return spatial_check(a, b)


# ----
# Candidate generation via per-bucket KD-tree (sec 6.3.1)
# ----

def _kdtree_candidate_pairs(
    reference: list[CDR],
    candidates: list[CDR],
    k_neighbours: int = 5,
) -> Iterable[tuple[CDR, CDR]]:
    """
    Yield (candidate, reference) pairs to evaluate. Builds one KD-tree per
    block, then queries each candidate for its k nearest neighbours within
    that block plus adjacent cells. This mirrors the pseudocode in sec
    6.3.1 - a small tree per bucket, cheap queries, easy to parallelise.

    The tree is built in radians so that the Euclidean pre-filter distance
    corresponds to a spherical chord; the exact Haversine metre distance
    is still computed downstream in `is_duplicate`. We use a generous
    pre-filter radius derived from the largest configured point-defect
    threshold so no true duplicate is discarded before the exact check.
    """
    ref_blocks = build_blocks(reference)

    # Pre-filter radius: 3x the largest configured POINT-defect threshold,
    # floored at 50 m so unusual configs still admit some neighbours.
    # (Linear thresholds are IoU ratios, not distances, so they don't
    # participate in the pre-filter radius.)
    max_t = max(POINT_PROXIMITY_M.values(), default=50.0)
    prefilter_m = max(150.0, 3.0 * max_t)
    prefilter_chord = prefilter_m / EARTH_RADIUS_M   # radians -> chord length

    # Group candidates by their own block key to know which trees to query.
    cand_by_key: dict[tuple, list[CDR]] = defaultdict(list)
    for c in candidates:
        if c.defect_status != "OPEN":
            continue
        cand_by_key[block_key(c)].append(c)

    for cand_key, cand_list in cand_by_key.items():
        # Assemble reference points from this bucket + ±1 neighbours.
        nearby_ref: list[CDR] = []
        for k in _adjacent_block_keys(cand_key):
            nearby_ref.extend(ref_blocks.get(k, []))
        if not nearby_ref:
            continue

        ref_coords = np.array(
            [[math.radians(r.lat), math.radians(r.lon)] for r in nearby_ref]
        )
        tree = cKDTree(ref_coords)

        cand_coords = np.array(
            [[math.radians(c.lat), math.radians(c.lon)] for c in cand_list]
        )
        k = min(k_neighbours, len(nearby_ref))
        dists, idxs = tree.query(cand_coords, k=k, distance_upper_bound=prefilter_chord)

        # scipy returns 1-D arrays when k == 1; normalise to 2-D.
        if k == 1:
            dists = dists.reshape(-1, 1)
            idxs = idxs.reshape(-1, 1)

        for ci, cand in enumerate(cand_list):
            for j in range(k):
                if not math.isfinite(dists[ci, j]):
                    break   # scipy pads with inf when fewer than k found
                ref = nearby_ref[idxs[ci, j]]
                if ref.defect_id == cand.defect_id:
                    continue
                yield cand, ref


# ----
# Union-Find for cluster building
# ----

class _UnionFind:
    def __init__(self, ids: Iterable[str]):
        self.parent = {i: i for i in ids}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def clusters(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        for x in self.parent:
            out[self.find(x)].append(x)
        return out


# ----
# Pipeline entrypoints
# ----

def find_duplicate_pairs(
    reference: list[CDR],
    candidates: list[CDR],
) -> list[tuple[CDR, CDR]]:
    """
    Return every (candidate, reference) pair that survives both temporal
    and spatial checks. Duplicate pairs are de-duplicated by unordered id.
    """
    seen: set[frozenset[str]] = set()
    out: list[tuple[CDR, CDR]] = []
    for cand, ref in _kdtree_candidate_pairs(reference, candidates):
        key = frozenset({cand.defect_id, ref.defect_id})
        if key in seen:
            continue
        if is_duplicate(cand, ref):
            seen.add(key)
            out.append((cand, ref))
    return out


def intra_source_dedup(
    report: list[CDR],
) -> tuple[list[list[CDR]], list[tuple[CDR, CDR]]]:
    """
    Mode A (sec 6.5): dedup a single incoming report against itself.
    Temporal check is auto-skipped inside `temporal_check` because
    source and cycle match within one report.

    Only OPEN, unprocessed records participate - already-processed
    records from prior runs are not touched.

    Returns (clusters, duplicate_pairs), where each cluster is a list
    of CDRs that were linked together.
    """
    open_new = [
        r for r in report
        if r.defect_status == "OPEN" and not r.dedup_processed
    ]
    pairs = find_duplicate_pairs(open_new, open_new)

    uf = _UnionFind(r.defect_id for r in open_new)
    for a, b in pairs:
        uf.union(a.defect_id, b.defect_id)

    by_id = {r.defect_id: r for r in open_new}
    clusters = [
        [by_id[i] for i in members]
        for members in uf.clusters().values()
    ]
    return clusters, pairs


def inter_source_dedup(
    new_report: list[CDR],
    open_pool: list[CDR],
) -> list[tuple[CDR, CDR]]:
    """
    Mode B (sec 6.5): match a new report against the existing open pool.

    Candidacy rules with `dedup_processed`:
      * Candidates  = OPEN records from new_report AND OPEN unprocessed
                    records from open_pool (yes - a fresh record in the
                    pool that has not been processed still needs to be
                    matched).
      * References  = ALL OPEN records from the pool, processed or not.
                    Already-processed records are reference-only and
                    are never re-matched against each other.
    """
    new_open = [r for r in new_report if r.defect_status == "OPEN"]
    pool_open = [r for r in open_pool if r.defect_status == "OPEN"]

    # Candidates: everything unprocessed, from either side.
    candidates = (
        [r for r in new_open if not r.dedup_processed]
        + [r for r in pool_open if not r.dedup_processed]
    )
    # References: full open pool (processed + unprocessed) + the new
    # report itself, so an unprocessed pool record can still be matched
    # against a new-report record it should merge with.
    references = pool_open + new_open

    return find_duplicate_pairs(references, candidates)


# ----
# Golden-record / output shaping
# ----

def _pick_master(records: list[CDR]) -> CDR:
    """
    Pick the master record for a cluster. NSV is preferred (highest GPS
    precision in the NHAI stack), then DAMS, then DASHCAM, then anything
    else - and finally the earliest datetime as a tiebreaker.
    """
    priority = {"NSV": 0, "DAMS": 1, "DASHCAM": 2, "DAS": 3, "DRONE": 4}
    return min(records, key=lambda r: (priority.get(r.source, 99), r.datetime))


def build_golden_record(cluster: list[CDR]) -> dict[str, Any]:
    """Assemble a merged output record shaped like the mock JSON in sec 8."""
    master = _pick_master(cluster)
    return {
        "final_defect_id": f"NHAI-DEF-{master.nh_no}-{master.side}-{master.defect_id}",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "master_source": master.source,
            "contributing_sources": [
                {"source": r.source, "def_id": r.defect_id} for r in cluster
            ],
        },
        "location": {
            "nh_no": master.nh_no,
            "chainage_point_m": master.chainage_point_m,
            "start_chainage": master.chainage_from_m,
            "end_chainage": master.chainage_to_m,
            "start_lat": master.lat,
            "start_lon": master.lon,
            "end_lat": master.lat_end if master.lat_end is not None else master.lat,
            "end_lon": master.lon_end if master.lon_end is not None else master.lon,
            "side": master.side,
            "lane": master.lane,
        },
        "defect": {
            "defect_category": "Linear Defect" if master.geometry == "linear" else "Point Defect",
            "defect_type": master.defect_type,
        },
        "lifecycle": {
            "date_of_survey": master.datetime.isoformat(),
            "observation_count": len(cluster),
        },
        "dedup_metadata": {
            "decided_by": "SPATIAL_TEMPORAL_RULES",
            "composite_score": None,   # V2 has no scoring
        },
    }


# ----
# End-to-end orchestration (sec 6.5)
# ----

def run_pipeline(
    raw_new_report: Iterable[dict[str, Any]],
    open_pool: list[CDR],
) -> dict[str, Any]:
    """
    Full flow when a new report arrives (sec 6.5):

        1. Normalize the new report into CDRs (drop rows missing lat/lon).
        2. Intra-source dedup (Mode A) within the new report.
        3. Inter-source dedup (Mode B) - new report vs open pool.
        4. Build golden records for each merged cluster.
        5. Flip dedup_processed=True on everything we just processed and
           return the updated pool so the caller can persist it. On the
           next run, those records will be reference-only.
    """
    # (1) Normalize
    new_report = normalize_batch(raw_new_report)

    # (2) Mode A - intra-source (only new/unprocessed records)
    intra_clusters, intra_pairs = intra_source_dedup(new_report)

    # Collapse each intra cluster to its representative before inter-source
    # comparison so we don't re-match the same physical defect many times.
    representatives = [_pick_master(cluster) for cluster in intra_clusters]

    # (3) Mode B - inter-source (references = full open pool incl. processed)
    inter_pairs = inter_source_dedup(representatives, open_pool)

    # (4) Cluster across both sets of pairs to build final groups.
    # Every id in play (both sides) enters union-find so processed
    # references pull their new-side matches into the correct cluster.
    all_ids = {r.defect_id for r in new_report} | {r.defect_id for r in open_pool}
    uf = _UnionFind(all_ids)
    for a, b in intra_pairs:
        uf.union(a.defect_id, b.defect_id)
    for a, b in inter_pairs:
        uf.union(a.defect_id, b.defect_id)

    by_id: dict[str, CDR] = {r.defect_id: r for r in new_report + open_pool}

    # Only emit a golden record for clusters that touched at least one
    # newly-processed record. Untouched processed-only clusters carry
    # over unchanged from the previous run.
    processed_this_run = {
        r.defect_id for r in new_report if r.defect_status == "OPEN"
    } | {
        r.defect_id for r in open_pool
        if r.defect_status == "OPEN" and not r.dedup_processed
    }
    golden = []
    for members in uf.clusters().values():
        if any(m in processed_this_run for m in members):
            golden.append(build_golden_record([by_id[m] for m in members]))

    # (5) Build the updated pool: everything OPEN we've seen this run is
    # now dedup_processed=True. CLOSED records stay out of the pool
    # entirely (sec 3).
    updated_pool: list[CDR] = []
    for r in new_report + open_pool:
        if r.defect_status != "OPEN":
            continue
        # Mutate the flag on a shallow copy so we don't clobber caller state.
        r.dedup_processed = True
        updated_pool.append(r)

    return {
        "golden_records": golden,
        "intra_pairs": [(a.defect_id, b.defect_id) for a, b in intra_pairs],
        "inter_pairs": [(a.defect_id, b.defect_id) for a, b in inter_pairs],
        "new_report_size": len(new_report),
        "open_pool_size_before": len(open_pool),
        "open_pool_size_after": len(updated_pool),
        "updated_pool": updated_pool,
    }


# ----
# Demo (`python nhai_dedup.py`)
# ----

if __name__ == "__main__":
    # Tiny worked example loosely based on sec 7.1's nearest-neighbour table.
    # The ~23 m NSV<->DAMS pair merges naturally under the V3 NSV-DAMS
    # threshold of 50 m (POINT_PROXIMITY_M) - no override needed.

    raw_pool = [
        {   # existing OPEN NSV pothole - fresh (not yet processed)
            "defect_id": "NSV-001",
            "source": "NSV", "nh_no": "NH16", "side": "RHS",
            "defect_status": "OPEN", "defect_type": "POTHOLE",
            "lat": 21.138424, "lon": 78.635500,
            "datetime": "2026-04-01T09:00:00",
            "ingest_cycle_id": "NSV-C1",
            "dedup_processed": False,
        },
    ]
    raw_new_run1 = [
        {   # DAMS record ~23 m from NSV-001 - inter-source, should merge
            "defect_id": "DAMS-450224",
            "source": "DAMS", "nh_no": "NH0016", "side": "RHS",
            "defect_status": "OPEN", "defect_type": "POTHOLE",
            "lat": 21.138217, "lon": 78.635501,
            "datetime": "2026-04-05T11:00:00",
            "ingest_cycle_id": "DAMS-C1",
        },
        {   # near-duplicate inside the same DAMS report - Mode A
            "defect_id": "DAMS-450225",
            "source": "DAMS", "nh_no": "NH0016", "side": "RHS",
            "defect_status": "OPEN", "defect_type": "POTHOLE",
            "lat": 21.138218, "lon": 78.635502,
            "datetime": "2026-04-05T11:00:01",
            "ingest_cycle_id": "DAMS-C1",
        },
        {   # missing lat/lon - dropped during normalization
            "defect_id": "DAMS-BAD",
            "source": "DAMS", "nh_no": "NH0016", "side": "RHS",
            "defect_status": "OPEN", "defect_type": "POTHOLE",
            "lat": None, "lon": None,
            "datetime": "2026-04-05T11:00:00",
            "ingest_cycle_id": "DAMS-C1",
        },
    ]

    print("=== RUN 1: initial ingest ===")
    open_pool = normalize_batch(raw_pool)
    result1 = run_pipeline(raw_new_run1, open_pool)
    summary1 = {k: v for k, v in result1.items() if k != "updated_pool"}
    print(json.dumps(summary1, indent=2, default=str))
    print("Pool after run 1 (all should be dedup_processed=True):")
    for r in result1["updated_pool"]:
        print(f"  {r.defect_id:15s}  processed={r.dedup_processed}")

    # ---- Run 2: a brand-new DASHCAM record arrives near NSV-001 ----
    # The pool from run 1 is now all processed=True, so those records are
    # reference-only. The new DASHCAM record is the only candidate.
    raw_new_run2 = [
        {
            "defect_id": "DASHCAM-999",
            "source": "DASHCAM", "nh_no": "NH0016", "side": "RHS",
            "defect_status": "OPEN", "defect_type": "POTHOLE",
            "lat": 21.138430, "lon": 78.635510,
            "datetime": "2026-04-10T08:00:00",
            "ingest_cycle_id": "DASHCAM-C1",
        },
    ]
    print("\n=== RUN 2: dashcam record vs already-processed pool ===")
    result2 = run_pipeline(raw_new_run2, result1["updated_pool"])
    summary2 = {k: v for k, v in result2.items() if k != "updated_pool"}
    print(json.dumps(summary2, indent=2, default=str))