"""Thin client for the Silfio API: portfolio CSV in, summary tables out."""

from __future__ import annotations

import gzip
import io
import json
import math
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import polars as pl
lazy import pyarrow as pa
lazy import pyarrow.parquet as pq
lazy import requests

TIMEOUT_S = 3600
# Long runs answer with a redirect every 30 seconds; allow the API's 12-hour runs.
MAX_REDIRECTS = 2000
# Dropped connections to retry; resending the run ID rejoins the same run.
MAX_RECONNECTS = 20


def load_portfolio(path) -> pl.DataFrame:
    if isinstance(path, pl.DataFrame):
        return path
    result = (
        pl.read_parquet(path)
        if str(path).lower().endswith(".parquet")
        else pl.read_csv(path)
    )
    return result


# Policies follow the Silfio API / engine CSV: one file holds insurance policies and reinsurance
# treaties (contract_type), properties map to policies through policy_ids, and policies map to
# treaties through reinsurance_ids. List columns are separated by ";".
POLICY_ALIASES = {
    "treaty_id": "policy_id",
    "treaty_ids": "reinsurance_ids",
    "carrier": "insurer",
    "counterparty": "insurer",
    "structure": "reinsurance_structure",
    "treaty_structure": "reinsurance_structure",
    "basis": "reinsurance_basis",
    "reinsurance_type": "reinsurance_basis",
    "attachment": "reinsurance_attachment",
    "limit": "reinsurance_limit",
    "premium": "reinsurance_premium",
    "deductible": "occurrence_attachment",
    "occurrence_deductible": "occurrence_attachment",
}
POLICY_TEMPLATE = """policy_id,policy_name,contract_type,insurer,reinsurer,inception_date,expiry_date,currency,occurrence_attachment,occurrence_limit,deductible_type,participation_pct,reinsurance_ids,reinsurance_structure,reinsurance_basis,cession_pct,reinsurance_attachment,reinsurance_limit,reinsurance_premium,reinstatements,reinstatement_premium_pct
POL-001,Property war,insurance,Insurer,,2026-01-01,2027-01-01,USD,250000,50000000,excess,1,QS-01;XL-01,,,,,,,,
QS-01,Quota share,reinsurance,,Reinsurer A,2026-01-01,2027-01-01,USD,,,,,,quota_share,,0.3,,,,,
XL-01,Cat XoL,reinsurance,,Reinsurer B,2026-01-01,2027-01-01,USD,,,,,,xol,per_occurrence,1,5000000,20000000,0,1,1
"""

POLICY_COLUMNS = POLICY_TEMPLATE.splitlines()[0].split(",")
POLICY_NUMBERS = (
    "occurrence_attachment",
    "occurrence_limit",
    "participation_pct",
    "cession_pct",
    "reinsurance_attachment",
    "reinsurance_limit",
    "reinsurance_premium",
    "reinstatements",
    "reinstatement_premium_pct",
)
OCCUPANCIES = (
    "airport",
    "amenity",
    "civic",
    "commercial",
    "critical_industrial",
    "education",
    "industrial",
    "medical",
    "military",
    "religious",
    "residential",
    "sports_entertainment",
    "transport",
    "transport_hub",
)


def policies_frame(source=None) -> pl.DataFrame:
    """Policies as an editable table: the template columns first, numbers as numbers."""
    df = (
        pl.read_csv(source, infer_schema=False)
        if source is not None
        else pl.DataFrame()
    )
    df = df.rename({c: _key(c) for c in df.columns})
    columns = POLICY_COLUMNS + [c for c in df.columns if c not in POLICY_COLUMNS]
    df = df.with_columns(
        pl.lit(None, dtype=pl.String).alias(c) for c in columns if c not in df.columns
    )
    result = df.select(columns).with_columns(
        pl.col(c).str.replace_all(",", "").cast(pl.Float64, strict=False)
        for c in POLICY_NUMBERS
    )
    return result


def split_ids(value) -> list[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        result = []
        return result
    result = [
        part.strip() for part in str(value).replace("|", ";").split(";") if part.strip()
    ]
    return result


def load_policies(source) -> tuple[list[dict], list[dict]]:
    """Insurance policies and reinsurance treaties from a policies CSV (path or bytes)."""
    df = pl.read_csv(source, infer_schema=False)
    df = df.rename({c: _key(c) for c in df.columns})
    df = df.rename(
        {
            c: POLICY_ALIASES[c]
            for c in df.columns
            if c in POLICY_ALIASES and POLICY_ALIASES[c] not in df.columns
        }
    )
    if "policy_id" not in df.columns:
        raise ValueError("the policies file needs a policy_id column")
    start = date.today()
    policies, treaties = [], []
    for line, row in enumerate(df.iter_rows(named=True), start=2):
        r = {
            k: (v.strip() if isinstance(v, str) else v) or None for k, v in row.items()
        }
        if not r.get("policy_id"):
            continue
        is_treaty = _key(r.get("contract_type") or "") == "reinsurance" or (
            not r.get("contract_type")
            and (
                r.get("reinsurance_structure")
                or _num(r, "reinsurance_limit")
                or _num(r, "cession_pct")
            )
        )
        currency = (r.get("currency") or "USD").upper()
        if is_treaty:
            structure = _key(
                r.get("reinsurance_structure") or r.get("reinsurance_basis") or ""
            )
            quota = structure in ("quota_share", "qs", "proportional")
            basis = (
                "quota_share"
                if quota
                else _key(r.get("reinsurance_basis") or "per_occurrence")
            )
            if basis not in REINSURANCE_BASES:
                raise ValueError(
                    f"row {line}: reinsurance_basis must be one of {', '.join(REINSURANCE_BASES)}"
                )
            treaty = {
                "treaty_id": r["policy_id"],
                "reinsurer": r.get("reinsurer"),
                "cedent": r.get("cedent") or r.get("insurer"),
                "basis": basis,
                "currency": currency,
                "cession_pct": _pct(r, "cession_pct", 1.0),
                "attachment": 0.0 if quota else _num(r, "reinsurance_attachment", 0.0),
                "premium": _num(r, "reinsurance_premium", 0.0),
                "reinstatements": 0 if quota else int(_num(r, "reinstatements", 0)),
                "reinstatement_premium_pct": (
                    0.0 if quota else _pct(r, "reinstatement_premium_pct", 0.0)
                ),
            }
            if not quota and _num(r, "reinsurance_limit") is not None:
                treaty["limit"] = _num(r, "reinsurance_limit")
            treaties.append({k: v for k, v in treaty.items() if v is not None})
            continue
        limit = _num(r, "occurrence_limit")
        if limit is None:
            raise ValueError(
                f"row {line} ({r['policy_id']}): occurrence_limit is required"
            )
        terms = {
            "occurrence_attachment": _num(r, "occurrence_attachment", 0.0),
            "occurrence_limit": limit,
            "deductible_type": (
                "franchise"
                if _key(r.get("deductible_type") or "") == "franchise"
                else "excess"
            ),
            "participation_pct": _pct(r, "participation_pct", 1.0),
        }
        if _num(r, "coinsurance_pct") is not None:
            terms["coinsurance_pct"] = _pct(r, "coinsurance_pct", 1.0)
        policy = {
            "policy_id": r["policy_id"],
            "policy_name": r.get("policy_name"),
            "insurer": r.get("insurer"),
            "broker": r.get("broker"),
            "inception_date": r.get("inception_date") or start.isoformat(),
            "expiry_date": r.get("expiry_date")
            or (start + timedelta(days=365)).isoformat(),
            "currency": currency,
            "insured_value": _num(r, "insured_value"),
            "insurance": terms,
            "reinsurance_ids": split_ids(r.get("reinsurance_ids")),
        }
        policies.append({k: v for k, v in policy.items() if v is not None})
    known = {t["treaty_id"] for t in treaties}
    for p in policies:
        missing = [i for i in p["reinsurance_ids"] if i not in known]
        if missing:
            raise ValueError(
                f"policy {p['policy_id']} refers to unknown treaty {', '.join(missing)}"
            )
    if treaties and not policies:
        raise ValueError("reinsurance treaties need at least one insurance policy")
    result = policies, treaties
    return result


def _key(value: str) -> str:
    result = "_".join(str(value).strip().lower().replace("-", " ").split())
    return result


def _num(row: dict, field: str, default=None):
    value = row.get(field)
    if value in (None, ""):
        return default
    try:
        result = float(str(value).replace(",", "").replace("%", ""))
        return result
    except ValueError:
        raise ValueError(f"{field} must be a number (got {value!r})") from None


def _pct(row: dict, field: str, default: float) -> float:
    """Fractions as 0.3 or percentages as 30 / 30%."""
    value = _num(row, field, default)
    result = value / 100 if value > 1 else value
    return result


REINSURANCE_BASES = ("quota_share", "per_risk", "per_occurrence", "aggregate")


def treaty_label(treaty: dict) -> str:
    """Market shorthand: 'QS 30%', '10m xs 5m per occurrence'."""
    if treaty["basis"] == "quota_share":
        result = f"QS {treaty.get('cession_pct', 1):.0%}"
        return result
    layer = f"{_short(treaty.get('limit', 0))} xs {_short(treaty.get('attachment', 0))}"
    share = treaty.get("cession_pct", 1)
    result = f"{layer} {treaty['basis'].replace('_', ' ')}" + (
        f" ({share:.0%})" if share < 1 else ""
    )
    return result


def _short(amount: float) -> str:
    for size, suffix in ((1e9, "bn"), (1e6, "m"), (1e3, "k")):
        if amount >= size:
            result = f"{amount / size:g}{suffix}"
            return result
    result = f"{amount:g}"
    return result


def build_payload(
    portfolio: pl.DataFrame,
    site_overrides: pl.DataFrame | None = None,
    country_overrides: pl.DataFrame | None = None,
    programme: tuple[list[dict], list[dict]] | None = None,
) -> dict:
    """Without a programme the run is ground-up only; with one, properties map to its
    policies through their policy_ids column."""
    sites = (
        {r["property_name_or_address"]: r for r in site_overrides.iter_rows(named=True)}
        if site_overrides is not None
        else {}
    )
    has_policies = bool(programme and programme[0])
    inventory = []
    for r in portfolio.iter_rows(named=True):
        item = {
            "property_name_or_address": r["property_name_or_address"],
            "policy_ids": split_ids(r.get("policy_ids")) if has_policies else [],
            "value": float(r["value"]),
            "currency": r["currency"],
            "latitude": float(r["latitude"]),
            "longitude": float(r["longitude"]),
            "iso3": r["iso3"],
            "property_sqm": _float_or_none(r.get("property_sqm")),
            "building_floors": _int_or_none(r.get("building_floors")),
            "building_height_m": _float_or_none(r.get("building_height_m")),
            "occupancy": r["occupancy"],
        }
        if r["property_name_or_address"] in sites:
            o = sites[r["property_name_or_address"]]
            item["location_factor_override"] = _float_or_none(o["location_factor"])
            item["occupancy_factor_override"] = _float_or_none(o["occupancy_factor"])
            probability = _float_or_none(o["standalone_probability_pct"])
            item["subthreshold_probability_override"] = (
                None if probability is None else probability / 100
            )
        inventory.append(item)
    policies = programme[0] if has_policies else []
    if has_policies:
        known = {p["policy_id"] for p in policies}
        for item in inventory:
            missing = [i for i in item["policy_ids"] if i not in known]
            if missing:
                raise ValueError(
                    f"{item['property_name_or_address']} refers to unknown policy {', '.join(missing)}"
                )
    payload = {"inventory": inventory, "insurance_policies": policies}
    if programme and programme[1]:
        payload["reinsurance"] = programme[1]
    if country_overrides is not None:
        event, hazard = {}, {}
        for c in country_overrides.iter_rows(named=True):
            if _float_or_none(c["onset_pct"]) is not None:
                event[c["iso3"]] = {"annual_prob": c["onset_pct"] / 100}
            if _float_or_none(c["damage_pct"]) is not None:
                hazard[c["iso3"]] = {"damage": c["damage_pct"] / 100}
        if event:
            payload["event_scenario"] = event
        if hazard:
            payload["hazard_scenario"] = hazard
    return payload


def is_scenario(payload: dict) -> bool:
    result = bool(
        payload.get("event_scenario")
        or payload.get("hazard_scenario")
        or any(
            any(
                i.get(key) is not None
                for key in (
                    "location_factor_override",
                    "occupancy_factor_override",
                    "subthreshold_probability_override",
                )
            )
            for i in payload["inventory"]
        )
    )
    return result


def run(
    api_url: str,
    api_key: str,
    payload: dict,
    on_progress=None,
    run_id: str | None = None,
) -> dict[str, pl.DataFrame]:
    """Run and wait; while waiting, pass the run's status to ``on_progress`` every few seconds."""
    endpoint = "/scenario" if is_scenario(payload) else "/run"
    run_id = run_id or uuid.uuid4().hex
    session = requests.Session()
    session.max_redirects = MAX_REDIRECTS
    # Not a with block: if the caller stops waiting (a cancelled run), leave the request
    # thread to finish on its own instead of blocking until the API answers.
    pool = ThreadPoolExecutor(max_workers=1)
    auth = {"X-API-Key": api_key} if api_key else {}
    body = gzip.compress(json.dumps(payload).encode())
    try:
        for attempt in range(MAX_RECONNECTS):
            request = pool.submit(
                session.post,
                api_url.rstrip("/") + endpoint,
                params={"rating_factors": "true"},
                data=body,
                headers={
                    "Content-Encoding": "gzip",
                    "Content-Type": "application/json",
                    "X-Run-ID": run_id,
                }
                | auth,
                timeout=TIMEOUT_S,
            )
            try:
                resp = await_response(request, api_url, api_key, run_id, on_progress)
                break
            except requests.ConnectionError:
                # The run carries on without us: resend to rejoin it, unless out of tries
                if attempt + 1 == MAX_RECONNECTS:
                    raise
                time.sleep(min(30, 2**attempt))
    finally:
        pool.shutdown(wait=False)
    if not resp.ok:
        raise RuntimeError(_error_detail(resp))
    with zipfile.ZipFile(io.BytesIO(resp.content)) as archive:
        tables = {
            Path(name).stem: pl.read_parquet(archive.read(name))
            for name in archive.namelist()
        }
    return tables


def fetch_run(
    api_url: str, api_key: str, run_id: str, on_progress=None
) -> dict[str, pl.DataFrame]:
    """Fetch an existing run without submitting it again."""
    session = requests.Session()
    session.max_redirects = MAX_REDIRECTS
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        request = pool.submit(
            session.get,
            api_url.rstrip("/") + f"/runs/{run_id}",
            headers={"X-API-Key": api_key} if api_key else {},
            timeout=TIMEOUT_S,
        )
        resp = await_response(request, api_url, api_key, run_id, on_progress)
    finally:
        pool.shutdown(wait=False)
    if not resp.ok:
        raise RuntimeError(_error_detail(resp))
    with zipfile.ZipFile(io.BytesIO(resp.content)) as archive:
        result = {
            Path(name).stem: pl.read_parquet(archive.read(name))
            for name in archive.namelist()
        }
        return result


def await_response(request, api_url: str, api_key: str, run_id: str, on_progress):
    """Wait for a pending request, passing the run's status to ``on_progress`` every few seconds."""
    while on_progress is not None and not wait([request], timeout=3).done:
        on_progress(run_status(api_url, api_key, run_id))
    result = request.result()
    return result


def cancel_run(api_url: str, api_key: str, run_id: str) -> None:
    """Ask the API to stop a run; it stops before its next batch."""
    requests.delete(
        api_url.rstrip("/") + f"/runs/{run_id}",
        headers={"X-API-Key": api_key} if api_key else {},
        timeout=10,
    )


def run_status(api_url: str, api_key: str, run_id: str) -> dict | None:
    """Queue position and percent done, or None before the run is queued or when the API runs inline."""
    try:
        resp = requests.get(
            api_url.rstrip("/") + f"/runs/{run_id}/status",
            headers={"X-API-Key": api_key} if api_key else {},
            timeout=10,
        )
    except requests.RequestException:
        return None
    result = resp.json() if resp.ok else None
    return result


def theatres_version(api_url: str, api_key: str) -> str:
    """Code that changes only when the API's theatre data does."""
    resp = requests.get(
        api_url.rstrip("/") + "/theatres/version",
        headers={"X-API-Key": api_key} if api_key else {},
        timeout=10,
    )
    if not resp.ok:
        raise RuntimeError(
            f"/theatres/version returned {resp.status_code}: {resp.text[:300]}"
        )
    result = resp.json()["version"]
    return result


def theatres(api_url: str, api_key: str, countries) -> pa.Table:
    """Theatre outlines and fighting shares for the given ISO3 codes."""
    resp = requests.get(
        api_url.rstrip("/") + "/theatres",
        params={"iso3": ",".join(countries)},
        headers={"X-API-Key": api_key} if api_key else {},
        timeout=60,
    )
    if not resp.ok:
        raise RuntimeError(f"/theatres returned {resp.status_code}: {resp.text[:300]}")
    result = pq.read_table(io.BytesIO(resp.content))
    return result


def display_theatres(
    theatres: pl.DataFrame,
    scenario_shares: pl.DataFrame | None = None,
    ongoing: bool = False,
    subthreshold: bool = False,
) -> pl.DataFrame:
    out = theatres.with_columns(pl.lit(None, dtype=pl.Float64).alias("scenario_share"))
    if subthreshold:
        result = out.with_columns(pl.col("subthreshold_share").alias("shown"))
        return result
    if scenario_shares is not None and not scenario_shares.is_empty():
        out = out.drop("scenario_share").join(
            scenario_shares.select(
                "iso3", "theatre_id", pl.col("share").alias("scenario_share")
            ),
            on=["iso3", "theatre_id"],
            how="left",
            validate="m:1",
            maintain_order="left",
        )
    model = (
        pl.coalesce(pl.col("ongoing_share").fill_nan(None), pl.col("share"))
        if ongoing
        else pl.col("share")
    )
    result = out.with_columns(
        pl.coalesce(pl.col("scenario_share").fill_nan(None), model).alias("shown")
    )
    return result


def site_results(
    portfolio: pl.DataFrame, tables: dict[str, pl.DataFrame]
) -> pl.DataFrame:
    by_site = (
        tables["inventory_summary"]
        .group_by("property_name_or_address")
        .agg(
            pl.col("expected_ground_up_loss").sum().alias("expected_loss"),
            pl.col("hit_frequency").max(),
        )
    )
    result = (
        portfolio.join(
            by_site, on="property_name_or_address", how="left", maintain_order="left"
        )
        .with_columns(
            pl.col("expected_loss", "hit_frequency").fill_nan(None).fill_null(0.0)
        )
        .join(
            exposure_values(portfolio, tables),
            on="property_name_or_address",
            how="left",
            validate="1:1",
        )
        .with_columns(
            pl.when(pl.col("value_usd") > 0)
            .then(pl.col("expected_loss") / pl.col("value_usd") * 1e4)
            .otherwise(None)
            .alias("bps")
        )
    )
    return result


def headline(tables: dict[str, pl.DataFrame]) -> dict:
    ps = tables["portfolio_summary"]
    gu = ps.filter(pl.col("layer") == "ground_up").row(0, named=True)
    insurer = ps.filter(pl.col("layer") == "insurer")
    net = insurer.row(0, named=True) if not insurer.is_empty() else None
    reinsurer = ps.filter(pl.col("layer") == "reinsurer")
    ceded = reinsurer.row(0, named=True) if not reinsurer.is_empty() else None
    result = {
        "reinsurer_expected_loss": (
            ceded["expected_loss"] if ceded is not None else None
        ),
        "expected_loss": gu["expected_loss"],
        "var_99": gu["var_99"],
        "tvar_99": gu["tvar_99"],
        "net_expected_loss": net["expected_loss"] if net is not None else None,
    }
    return result


def _error_detail(resp: requests.Response) -> str:
    """The API's own explanation when it gives one, else the status and body."""
    try:
        detail = resp.json().get("detail")
    except ValueError:
        detail = None
    if isinstance(detail, str) and detail:
        result = f"{detail} (HTTP {resp.status_code})"
        return result
    result = f"HTTP {resp.status_code}: {resp.text[:500]}"
    return result


def _float_or_none(v):
    try:
        v = float(v)
    except TypeError, ValueError:
        return None
    result = None if math.isnan(v) else v
    return result


def _int_or_none(v):
    v = _float_or_none(v)
    result = None if v is None else int(v)
    return result


def pricing_details(
    portfolio: pl.DataFrame, tables: dict[str, pl.DataFrame]
) -> pl.DataFrame:
    """Workbook-style property drivers, preserving unavailable values as null."""
    details = portfolio.select("property_name_or_address", "iso3")
    sources = (
        (
            "rating_factors",
            "property_name_or_address",
            {
                "building_type": pl.String,
                "value_usd": pl.Float64,
                "location_factor": pl.Float64,
                "occupancy_factor": pl.Float64,
            },
        ),
        (
            "inventory_summary",
            "property_name_or_address",
            {
                "property_value": pl.Float64,
                "hit_frequency": pl.Float64,
                "subthreshold_hit_percentage": pl.Float64,
                "expected_ground_up_loss": pl.Float64,
                "ground_up_tvar_99": pl.Float64,
            },
        ),
        (
            "conflict_summary",
            "iso3",
            {
                "conflicts_simulated_ratio": pl.Float64,
                "ongoing_conflicts": pl.Int64,
                "mean_damage_conditional": pl.Float64,
            },
        ),
    )
    for name, key, columns in sources:
        source = tables.get(name, pl.DataFrame())
        available = [column for column in columns if column in source.columns]
        if key in source.columns and available:
            details = details.join(
                source.select(key, *available),
                on=key,
                how="left",
                validate="m:1",
                maintain_order="left",
            )
        details = details.with_columns(
            pl.lit(None, dtype=dtype).alias(column)
            for column, dtype in columns.items()
            if column not in details.columns
        )
    details = (
        details.drop("value_usd")
        .join(
            exposure_values(portfolio, tables),
            on="property_name_or_address",
            how="left",
            validate="1:1",
        )
        .with_columns(
            (pl.col("subthreshold_hit_percentage") / 100).alias("subthreshold_share"),
        )
    )
    result = details.with_columns(
        pl.when((pl.col("value_usd") > 0) & (pl.col("hit_frequency") > 0))
        .then(
            pl.col("expected_ground_up_loss")
            / (pl.col("value_usd") * pl.col("hit_frequency"))
        )
        .otherwise(None)
        .alias("vulnerability_if_hit"),
        pl.when(pl.col("value_usd") > 0)
        .then(pl.col("expected_ground_up_loss") / pl.col("value_usd") * 1e4)
        .otherwise(None)
        .alias("loss_cost_bps"),
    ).drop("property_value", "subthreshold_hit_percentage")
    return result


def policy_details(
    tables: dict[str, pl.DataFrame],
    programme: tuple[list[dict], list[dict]] | None,
    sites: pl.DataFrame,
) -> pl.DataFrame | None:
    """One row per policy: its terms, covered value and the API's expected waterfall."""
    summary = tables.get("policy_summary", pl.DataFrame())
    if not programme or not programme[0] or "policy_id" not in summary.columns:
        return None
    covered = (
        sites.select(
            "value_usd",
            pl.col("policy_ids").cast(pl.String).str.split(";").alias("policy_id"),
        )
        .explode("policy_id")
        .with_columns(pl.col("policy_id").str.strip_chars())
        .group_by("policy_id")
        .agg(pl.col("value_usd").sum().alias("covered_value_usd"))
        if "policy_ids" in sites.columns
        else pl.DataFrame(
            schema={"policy_id": pl.String, "covered_value_usd": pl.Float64}
        )
    )
    terms = pl.DataFrame(
        [
            {
                "policy_id": p["policy_id"],
                "policy_name": p.get("policy_name"),
                "currency": p["currency"],
                "deductible": p["insurance"]["occurrence_attachment"],
                "limit": p["insurance"]["occurrence_limit"],
                "participation": p["insurance"]["participation_pct"],
                "treaties": "; ".join(p.get("reinsurance_ids", [])) or None,
            }
            for p in programme[0]
        ],
        schema_overrides={"policy_name": pl.String, "treaties": pl.String},
    )
    result = terms.join(covered, on="policy_id", how="left").join(
        summary.drop("insurer", strict=False), on="policy_id", how="left"
    )
    return result


@lru_cache(maxsize=1)
def country_regions() -> dict[str, str]:
    """Bundled snapshot of Silfio's portfolio ISO3-to-region classification."""
    result = dict(_countries().select("iso3", "region").iter_rows())
    return result


@lru_cache(maxsize=1)
def country_names() -> dict[str, str]:
    """ISO3 codes Silfio accepts for current countries and territories, by name."""
    named = _countries().filter(pl.col("country").is_not_null()).sort("country")
    result = dict(named.select("iso3", "country").iter_rows())
    return result


def _countries() -> pl.DataFrame:
    result = pl.read_csv(Path(__file__).parent / "data" / "country_regions.csv")
    return result


def sort_locations(frame: pl.DataFrame) -> pl.DataFrame:
    """Group display rows geographically without changing model input ordering."""
    result = frame.with_columns(
        pl.col("iso3")
        .replace_strict(country_regions(), default="Unknown / other")
        .alias("region")
    ).sort("region", "iso3", "property_name_or_address")
    return result


def exposure_values(
    portfolio: pl.DataFrame, tables: dict[str, pl.DataFrame]
) -> pl.DataFrame:
    """USD exposure from the run; never treat a non-USD input as USD.

    Prefer API-converted property values, then the run's own FX rates. Original
    values are a valid fallback only for USD inputs. No live FX lookup is needed.
    """
    values = portfolio.select("property_name_or_address")
    candidates = []
    for table_name, column in (
        ("rating_factors", "value_usd"),
        ("inventory_summary", "property_value"),
    ):
        table = tables.get(table_name, pl.DataFrame())
        if {"property_name_or_address", column}.issubset(table.columns):
            alias = f"_{table_name}_usd"
            values = values.join(
                table.select(
                    "property_name_or_address",
                    pl.col(column).cast(pl.Float64).alias(alias),
                ),
                on="property_name_or_address",
                how="left",
                validate="1:1",
                maintain_order="left",
            )
            candidates.append(pl.col(alias).fill_nan(None))
    if {"currency", "value"}.issubset(portfolio.columns):
        values = values.join(
            portfolio.select("property_name_or_address", "currency", "value"),
            on="property_name_or_address",
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        fx = tables.get("fx_rates", pl.DataFrame())
        if {"currency", "units_per_usd"}.issubset(fx.columns):
            values = values.join(
                fx.select("currency", "units_per_usd"),
                on="currency",
                how="left",
                validate="m:1",
            )
            candidates.append(
                pl.when(pl.col("units_per_usd") > 0).then(
                    pl.col("value") / pl.col("units_per_usd")
                )
            )
        candidates.append(
            pl.when(pl.col("currency").str.to_uppercase() == "USD").then(
                pl.col("value")
            )
        )
    result = values.select(
        "property_name_or_address",
        pl.coalesce(*candidates, pl.lit(None, dtype=pl.Float64)).alias("value_usd"),
    )
    return result
