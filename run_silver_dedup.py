"""
NHAI Silver Deduplication & Validation Runner (EC2 / S3 / Local).

Runs `nhai_dedup_updated.py` (without modifying its deduplication logic) across
all discovered surveys in Silver, generates a single 10-sheet Excel validation
workbook, and optionally writes deduplicated Parquet + CSV files with
`Is_Deduped` and `Merge_id` columns.

-------------------------------------------------------------------------------
HOW TO RUN ON EC2 (after pushing to GitHub)
-------------------------------------------------------------------------------
1. SSH into your EC2 instance and clone the repository:
       git clone <YOUR_GITHUB_REPO_URL>
       cd Deduplication_script

2. Create a Python virtual environment and install dependencies:
       python3 -m venv .venv
       source .venv/bin/activate
       pip install -r requirements.txt

3. Ensure the EC2 instance has an IAM role (or `aws configure` credentials)
   with `s3:ListBucket`, `s3:GetObject`, and `s3:PutObject` permissions on
   bucket `dhms-new-stgae`.

4. Run against S3 (uses the default Silver & validation paths):
       python run_silver_dedup.py

   Or pass explicit S3 paths (including optional deduped data output & pool):
       python run_silver_dedup.py \\
         --silver-base "s3://dhms-new-stgae/DHMS/NSV/Silver" \\
         --validation-output "s3://dhms-new-stgae/DHMS/NSV/Silver/logs check/dedup_validation_summary.xlsx" \\
         --output-base "s3://dhms-new-stgae/DHMS/NSV/Silver_deduped" \\
         --open-pool "s3://dhms-new-stgae/DHMS/NSV/Silver/logs check/open_pool.parquet"

5. Run locally on a sample folder (for testing before S3):
       python run_silver_dedup.py \\
         --silver-base "./Silver" \\
         --validation-output "./silver_deduped_output/dedup_validation_summary.xlsx" \\
         --output-base "./silver_deduped_output"
-------------------------------------------------------------------------------
"""

from __future__ import annotations

import argparse
import io
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import boto3
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import nhai_dedup_updated as dedup


DEFAULT_SILVER_BASE = "s3://dhms-new-stgae/DHMS/NSV/Silver"
DEFAULT_VALIDATION_OUTPUT = (
    "s3://dhms-new-stgae/DHMS/NSV/Silver/logs check/dedup_validation_summary.xlsx"
)
DEFAULT_SURVEY_LIST = str(Path(__file__).resolve().parent / "New survey list.xlsx")

# 10 Silver Parquet tables to process (the 8 "do not consider" tables are excluded).
TARGET_TABLES = [
    "master_cracking_10m",
    "master_cracking_as_per_ca",
    "master_pothole",
    "master_ravelling",
    "master_ravelling_10m",
    "master_roughness_as_per_ca",
    "master_roughness_child_10m",
    "master_roughness_parent",
    "master_rutting_as_per_ca",
    "master_rutting_child_10m",
]

VALIDATION_COLUMNS = [
    "S.No",
    "Zone",
    "Phase",
    "Cycle",
    "UPC",
    "Total Rows",
    "Is_Deduped = YES",
    "Is_Deduped = NO",
    "Duplicate Pairs",
]

# Map Silver `defect_type` values to canonical keys in `dedup.DEFECT_GEOMETRY`.
DEFECT_TYPE_MAP = {
    "CRACKING": "CRACK",
    "CRACK": "CRACK",
    "POTHOLE": "POTHOLE",
    "RAVELLING": "RAVELLING",
    "ROUGHNESS": "ROUGHNESS",
    "RUTTING": "RUT",
    "RUT": "RUT",
}

SURVEY_PATH_RE = re.compile(
    r"Zone=([^/]+)/Phase=([^/]+)/Cycle=([^/]+)/UPC=([^/]+)/?$"
)


@dataclass
class SurveyLocation:
    zone: str
    phase: str
    cycle: str
    upc: str
    base_uri: str          # e.g. s3://bucket/DHMS/NSV/Silver/Zone=.../UPC=...
    is_flat_local: bool = False

    @property
    def rel_partition(self) -> str:
        return f"Zone={self.zone}/Phase={self.phase}/Cycle={self.cycle}/UPC={self.upc}"


# ---------------------------------------------------------------------------
# S3 / Local I/O helpers
# ---------------------------------------------------------------------------

def _is_s3(uri: str) -> bool:
    return uri.startswith("s3://")


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    without_scheme = uri[len("s3://"):]
    bucket, _, key = without_scheme.partition("/")
    return bucket, key.rstrip("/")


def _s3_list_prefixes(s3_client: Any, bucket: str, prefix: str) -> list[str]:
    """List immediate child common prefixes under `s3://bucket/prefix/`."""
    norm_prefix = f"{prefix}/" if prefix and not prefix.endswith("/") else prefix
    paginator = s3_client.get_paginator("list_objects_v2")
    prefixes: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=norm_prefix, Delimiter="/"):
        for cp in page.get("CommonPrefixes", []):
            prefixes.append(cp["Prefix"])
    return prefixes


def _s3_object_exists(s3_client: Any, bucket: str, key: str) -> bool:
    try:
        s3_client.head_object(Bucket=bucket, Key=key)
        return True
    except s3_client.exceptions.ClientError:
        return False


def _read_parquet_table(uri: str, s3_client: Any | None = None) -> pa.Table | None:
    """Read a Parquet file from S3 or local disk. Returns None if missing."""
    if _is_s3(uri):
        assert s3_client is not None
        bucket, key = _parse_s3_uri(uri)
        if not _s3_object_exists(s3_client, bucket, key):
            return None
        obj = s3_client.get_object(Bucket=bucket, Key=key)
        return pq.read_table(io.BytesIO(obj["Body"].read()))

    path = Path(uri)
    if not path.exists():
        return None
    return pq.read_table(path)


def _write_parquet_table(table: pa.Table, uri: str, s3_client: Any | None = None) -> None:
    if _is_s3(uri):
        assert s3_client is not None
        bucket, key = _parse_s3_uri(uri)
        buf = io.BytesIO()
        pq.write_table(table, buf)
        s3_client.put_object(Bucket=bucket, Key=key, Body=buf.getvalue())
        return

    path = Path(uri)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def _write_csv_from_table(table: pa.Table, uri: str, s3_client: Any | None = None) -> None:
    csv_bytes = table.to_pandas().to_csv(index=False).encode("utf-8")
    if _is_s3(uri):
        assert s3_client is not None
        bucket, key = _parse_s3_uri(uri)
        s3_client.put_object(Bucket=bucket, Key=key, Body=csv_bytes)
        return

    path = Path(uri)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(csv_bytes)


def _write_excel_workbook(
    sheets: dict[str, pd.DataFrame],
    uri: str,
    s3_client: Any | None = None,
) -> None:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            # Excel sheet names are capped at 31 chars.
            df.to_excel(writer, sheet_name=sheet_name[:31], index=False)

    if _is_s3(uri):
        assert s3_client is not None
        bucket, key = _parse_s3_uri(uri)
        s3_client.put_object(Bucket=bucket, Key=key, Body=buf.getvalue())
        return

    path = Path(uri)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.getvalue())


# ---------------------------------------------------------------------------
# Survey discovery / loading from survey list Excel
# ---------------------------------------------------------------------------

def _s3_prefix_has_objects(s3_client: Any, bucket: str, prefix: str) -> bool:
    norm_prefix = f"{prefix}/" if prefix and not prefix.endswith("/") else prefix
    resp = s3_client.list_objects_v2(Bucket=bucket, Prefix=norm_prefix, MaxKeys=1)
    return resp.get("KeyCount", 0) > 0


def _resolve_survey_uri(
    silver_base: str,
    zone: str,
    phase: str,
    cycle: str,
    upc: str,
    s3_client: Any | None = None,
) -> str:
    """
    Build the survey folder URI. Checks `UPC={upc_underscore}/dlm_kpi_new`
    first (e.g. `.../Zone=B/Phase=2/Cycle=1/UPC=N_02001_04007_RJ/dlm_kpi_new`),
    then falls back to without `dlm_kpi_new` or with raw slash UPC.
    """
    base = silver_base.rstrip("/")
    upc_underscore = upc.replace("/", "_")
    rel_underscore = f"Zone={zone}/Phase={phase}/Cycle={cycle}/UPC={upc_underscore}"
    rel_raw = f"Zone={zone}/Phase={phase}/Cycle={cycle}/UPC={upc}"

    candidates = [
        f"{base}/{rel_underscore}/dlm_kpi_new",
        f"{base}/{rel_underscore}",
    ]
    if rel_raw != rel_underscore:
        candidates.extend([
            f"{base}/{rel_raw}/dlm_kpi_new",
            f"{base}/{rel_raw}",
        ])

    if _is_s3(silver_base):
        assert s3_client is not None
        for cand in candidates:
            bucket, key = _parse_s3_uri(cand)
            if _s3_prefix_has_objects(s3_client, bucket, key):
                return cand
        return candidates[0]

    for cand in candidates:
        if Path(cand).is_dir():
            return cand
    return candidates[0]


def load_surveys_from_excel(
    excel_path: str,
    silver_base: str,
    s3_client: Any | None = None,
) -> list[SurveyLocation]:
    """Load only the target surveys listed in `New survey list.xlsx`."""
    df = pd.read_excel(excel_path)
    required = {"Zone", "Phase", "Cycle", "UPC"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{excel_path} is missing required columns: {sorted(missing)}")

    surveys: list[SurveyLocation] = []
    for idx, row in df.iterrows():
        zone = str(row["Zone"]).strip()
        phase = str(row["Phase"]).strip()
        cycle = str(row["Cycle"]).strip()
        upc = str(row["UPC"]).strip()
        base_uri = _resolve_survey_uri(silver_base, zone, phase, cycle, upc, s3_client)
        surveys.append(
            SurveyLocation(
                zone=zone,
                phase=phase,
                cycle=cycle,
                upc=upc,
                base_uri=base_uri,
            )
        )
    return surveys


def discover_surveys(silver_base: str, s3_client: Any | None = None) -> list[SurveyLocation]:
    """
    Discover all `Zone=.../Phase=.../Cycle=.../UPC=.../` survey folders under
    `silver_base`. Falls back to a single flat local folder if `silver_base`
    is a local directory containing Parquet files directly.
    """
    if _is_s3(silver_base):
        assert s3_client is not None
        bucket, base_key = _parse_s3_uri(silver_base)
        surveys: list[SurveyLocation] = []
        for zone_p in _s3_list_prefixes(s3_client, bucket, base_key):
            if not zone_p.rstrip("/").split("/")[-1].startswith("Zone="):
                continue
            for phase_p in _s3_list_prefixes(s3_client, bucket, zone_p):
                for cycle_p in _s3_list_prefixes(s3_client, bucket, phase_p):
                    for upc_p in _s3_list_prefixes(s3_client, bucket, cycle_p):
                        m = SURVEY_PATH_RE.search(upc_p)
                        if m:
                            z, ph, cy, u = m.groups()
                            surveys.append(
                                SurveyLocation(
                                    zone=z,
                                    phase=ph,
                                    cycle=cy,
                                    upc=u,
                                    base_uri=f"s3://{bucket}/{upc_p.rstrip('/')}",
                                )
                            )
        return sorted(surveys, key=lambda s: (s.zone, s.phase, s.cycle, s.upc))

    base_path = Path(silver_base)
    partitioned: list[SurveyLocation] = []
    for upc_dir in base_path.glob("Zone=*/Phase=*/Cycle=*/UPC=*"):
        if not upc_dir.is_dir():
            continue
        m = SURVEY_PATH_RE.search(str(upc_dir).replace("\\", "/"))
        if m:
            z, ph, cy, u = m.groups()
            partitioned.append(
                SurveyLocation(
                    zone=z,
                    phase=ph,
                    cycle=cy,
                    upc=u,
                    base_uri=str(upc_dir),
                )
            )
    if partitioned:
        return sorted(partitioned, key=lambda s: (s.zone, s.phase, s.cycle, s.upc))

    # Flat local folder fallback (e.g. `./Silver/*.parquet`).
    z, ph, cy, u = _infer_metadata_from_flat_dir(base_path)
    return [
        SurveyLocation(
            zone=z,
            phase=ph,
            cycle=cy,
            upc=u,
            base_uri=str(base_path),
            is_flat_local=True,
        )
    ]


def _infer_metadata_from_flat_dir(base_path: Path) -> tuple[str, str, str, str]:
    for table_name in TARGET_TABLES:
        p = base_path / f"{table_name}.parquet"
        if p.exists():
            pf = pq.ParquetFile(p)
            if pf.metadata.num_rows > 0:
                cols = [c for c in ("zone", "phase", "cycle", "upc", "upc_code") if c in pf.schema_arrow.names]
                t = pf.read_row_group(0, columns=cols)
                row = {c: t[c][0].as_py() for c in cols}
                return (
                    str(row.get("zone") or ""),
                    str(row.get("phase") or ""),
                    str(row.get("cycle") or ""),
                    str(row.get("upc") or row.get("upc_code") or ""),
                )
    return ("", "", "", "")


# ---------------------------------------------------------------------------
# Deduplication & mapping (logic delegated directly to nhai_dedup_updated)
# ---------------------------------------------------------------------------

def _to_raw_record(row: dict[str, Any]) -> dict[str, Any]:
    """Map a Silver Parquet row dict to the input format expected by `normalize_record`."""
    raw_defect = str(row.get("defect_type") or "").strip().upper()
    canonical_defect = DEFECT_TYPE_MAP.get(raw_defect, raw_defect)

    is_linear = dedup.DEFECT_GEOMETRY.get(canonical_defect) == "linear"
    if is_linear:
        lat = row.get("start_lat") if row.get("start_lat") is not None else row.get("defect_lat")
        lon = row.get("start_long") if row.get("start_long") is not None else row.get("defect_long")
        lat_end = row.get("end_lat")
        lon_end = row.get("end_long")
    else:
        lat = row.get("defect_lat") if row.get("defect_lat") is not None else row.get("start_lat")
        lon = row.get("defect_long") if row.get("defect_long") is not None else row.get("start_long")
        lat_end = None
        lon_end = None

    cycle = row.get("cycle")
    upc = row.get("upc") or row.get("upc_code") or ""
    ingest_cycle_id = f"{upc}_C{cycle}" if cycle is not None else str(upc or "CYCLE_1")

    return {
        "defect_id": str(row["id"]),
        "source": row.get("source_system") or row.get("sources") or "NSV",
        "nh_no": row.get("nh_number"),
        "side": row.get("side"),
        "defect_status": "OPEN",
        "defect_type": canonical_defect,
        "lat": lat,
        "lon": lon,
        "lat_end": lat_end,
        "lon_end": lon_end,
        "datetime": row.get("datetime") or row.get("observed_at"),
        "ingest_cycle_id": ingest_cycle_id,
        "lane": row.get("lane"),
        "upc": row.get("upc"),
        "chainage_from_m": row.get("start_chainage"),
        "chainage_to_m": row.get("end_chainage"),
        "chainage_point_m": row.get("defect_chainage"),
    }


def _is_valid_for_dedup(raw_rec: dict[str, Any]) -> bool:
    """
    Validate that a row can be normalized and matched by `nhai_dedup_updated`
    without raising ValueError/TypeError (e.g. missing side, nh_no, datetime,
    out-of-range coordinates, or linear rows missing endpoint/chainage).
    Invalid rows are skipped from matching and stay in output as Is_Deduped=NO.
    """
    try:
        cdr = dedup.normalize_record(raw_rec)
    except (ValueError, TypeError):
        return False
    if cdr is None:
        return False
    if cdr.geometry == "linear":
        if (
            cdr.lat_end is None
            or cdr.lon_end is None
            or cdr.chainage_from_m is None
            or cdr.chainage_to_m is None
        ):
            return False
    return True


def _build_merge_map(pairs: list[tuple[str, str]]) -> dict[str, list[str]]:
    """
    Build connected components from duplicate pairs and map each record ID
    to the sorted list of other record IDs in its duplicate cluster.
    """
    if not pairs:
        return {}

    all_ids = {a for a, _ in pairs} | {b for _, b in pairs}
    uf = dedup._UnionFind(all_ids)
    for a, b in pairs:
        uf.union(a, b)

    merge_map: dict[str, list[str]] = {}
    for members in uf.clusters().values():
        if len(members) <= 1:
            continue
        sorted_members = sorted(members)
        for m in sorted_members:
            merge_map[m] = [other for other in sorted_members if other != m]
    return merge_map


def _load_open_pool(open_pool_uri: str | None, s3_client: Any | None) -> list[dedup.CDR]:
    if not open_pool_uri:
        return []
    table = _read_parquet_table(open_pool_uri, s3_client)
    if table is None:
        return []
    return dedup.normalize_batch(table.to_pylist())


def _save_open_pool(
    pool: list[dedup.CDR],
    open_pool_uri: str | None,
    s3_client: Any | None,
) -> None:
    if not open_pool_uri or not pool:
        return
    rows = [asdict(r) for r in pool]
    table = pa.Table.from_pylist(rows)
    _write_parquet_table(table, open_pool_uri, s3_client)


def process_survey_table(
    survey: SurveyLocation,
    table_name: str,
    open_pool: list[dedup.CDR],
    s3_client: Any | None,
    output_base: str | None,
    write_csv: bool,
) -> tuple[dict[str, Any], list[dedup.CDR]]:
    in_uri = f"{survey.base_uri.rstrip('/')}/{table_name}.parquet"
    table = _read_parquet_table(in_uri, s3_client)
    if table is None or table.num_rows == 0:
        return {
            "Total Rows": 0,
            "Is_Deduped = YES": 0,
            "Is_Deduped = NO": 0,
            "Duplicate Pairs": 0,
        }, open_pool

    rows = table.to_pylist()
    raw_records = [rec for rec in (_to_raw_record(r) for r in rows) if _is_valid_for_dedup(rec)]
    result = dedup.run_pipeline(raw_records, open_pool=open_pool)

    all_pairs = result["intra_pairs"] + result["inter_pairs"]
    merge_map = _build_merge_map(all_pairs)

    is_deduped_col: list[str] = []
    merge_id_col: list[str | None] = []
    for r in rows:
        rid = str(r["id"])
        similar_ids = merge_map.get(rid)
        if similar_ids:
            is_deduped_col.append("YES")
            merge_id_col.append(",".join(similar_ids))
        else:
            is_deduped_col.append("NO")
            merge_id_col.append(None)

    if output_base:
        out_table = table.append_column("Is_Deduped", pa.array(is_deduped_col, type=pa.string()))
        out_table = out_table.append_column("Merge_id", pa.array(merge_id_col, type=pa.string()))
        out_prefix = (
            output_base.rstrip("/")
            if survey.is_flat_local
            else f"{output_base.rstrip('/')}/{survey.rel_partition}"
        )
        _write_parquet_table(out_table, f"{out_prefix}/{table_name}.parquet", s3_client)
        if write_csv:
            _write_csv_from_table(out_table, f"{out_prefix}/{table_name}.csv", s3_client)

    yes_count = sum(1 for v in is_deduped_col if v == "YES")
    return {
        "Total Rows": len(rows),
        "Is_Deduped = YES": yes_count,
        "Is_Deduped = NO": len(rows) - yes_count,
        "Duplicate Pairs": len(all_pairs),
    }, result["updated_pool"]


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run NHAI deduplication across Silver surveys and write a 10-sheet Excel validation workbook."
    )
    parser.add_argument(
        "--silver-base",
        default=DEFAULT_SILVER_BASE,
        help=f"S3 prefix or local directory containing Silver surveys (default: {DEFAULT_SILVER_BASE})",
    )
    parser.add_argument(
        "--validation-output",
        default=DEFAULT_VALIDATION_OUTPUT,
        help=f"Output Excel (.xlsx) path on S3 or local disk (default: {DEFAULT_VALIDATION_OUTPUT})",
    )
    parser.add_argument(
        "--output-base",
        default=None,
        help="Optional S3 prefix or local directory to write deduped Parquet/CSV files with Is_Deduped and Merge_id.",
    )
    parser.add_argument(
        "--open-pool",
        default=None,
        help="Optional S3 or local Parquet path to persist/reload the open_pool CDR state across runs.",
    )
    parser.add_argument(
        "--survey-list",
        default=DEFAULT_SURVEY_LIST,
        help=f"Excel file listing the target surveys (Zone, Phase, Cycle, UPC) to process (default: {DEFAULT_SURVEY_LIST}).",
    )
    parser.add_argument(
        "--discover-all",
        action="store_true",
        help="Ignore --survey-list and scan all surveys under --silver-base instead.",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Skip CSV output when --output-base is set (writes Parquet only).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    needs_s3 = any(
        _is_s3(u)
        for u in (args.silver_base, args.validation_output, args.output_base or "", args.open_pool or "")
        if u
    )
    s3_client = boto3.client("s3") if needs_s3 else None

    print(f"Silver base:       {args.silver_base}")
    print(f"Validation output: {args.validation_output}")
    if not args.discover_all and args.survey_list:
        print(f"Survey list:       {args.survey_list}")
    if args.output_base:
        print(f"Deduped output:    {args.output_base}")
    if args.open_pool:
        print(f"Open pool state:   {args.open_pool}")

    if args.discover_all or not args.survey_list:
        surveys = discover_surveys(args.silver_base, s3_client)
    else:
        surveys = load_surveys_from_excel(args.survey_list, args.silver_base, s3_client)
    print(f"\nLoaded {len(surveys)} survey(s).\n")

    # Independent open_pool per table if --open-pool is used, or fresh [] per survey/table.
    base_pool = _load_open_pool(args.open_pool, s3_client)
    sheet_rows: dict[str, list[dict[str, Any]]] = {t: [] for t in TARGET_TABLES}

    for idx, survey in enumerate(surveys, start=1):
        print(f"[{idx}/{len(surveys)}] {survey.rel_partition}")
        for table_name in TARGET_TABLES:
            metrics, updated_pool = process_survey_table(
                survey=survey,
                table_name=table_name,
                open_pool=list(base_pool) if args.open_pool else [],
                s3_client=s3_client,
                output_base=args.output_base,
                write_csv=not args.no_csv,
            )
            if args.open_pool:
                base_pool = updated_pool

            sheet_rows[table_name].append({
                "S.No": idx,
                "Zone": survey.zone,
                "Phase": survey.phase,
                "Cycle": survey.cycle,
                "UPC": survey.upc,
                **metrics,
            })

    sheets = {
        table_name: pd.DataFrame(rows, columns=VALIDATION_COLUMNS)
        for table_name, rows in sheet_rows.items()
    }
    _write_excel_workbook(sheets, args.validation_output, s3_client)
    if args.open_pool:
        _save_open_pool(base_pool, args.open_pool, s3_client)

    print(f"\nSaved 10-sheet validation workbook to: {args.validation_output}")


if __name__ == "__main__":
    main()
