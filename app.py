"""Silfio dashboard: a portfolio on a world map, baseline and scenario."""

import hashlib
import json
import os
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import streamlit as st

from silfio_dashboard import portfolio_input, scenario_ui
from silfio_dashboard import silfio_client as sc
from silfio_dashboard.session_memo import memo

# Results and map code are only needed after a portfolio has been entered.
lazy from silfio_dashboard import results_ui

HERE = Path(__file__).resolve().parent
SCENARIOS_FILE = HERE / "silfio_dashboard" / "data" / "scenarios.csv"
LOGO = HERE / "assets" / "silfio_logo.png"
st.set_page_config(page_title="Silfio", page_icon=str(LOGO), layout="wide")
st.logo(str(LOGO), size="large")


def secret(name: str, default: str = "") -> str:
    try:
        result = st.secrets[name]
        return result
    except KeyError, FileNotFoundError:
        result = os.getenv(name, default)
        return result


API_URL = secret("SILFIO_API_URL", "https://silfio-production.up.railway.app")
BOOKS_DIR = Path(secret("SILFIO_BOOKS_DIR", str(HERE / "books"))).expanduser()
CONFIGURED_API_KEY = secret("SILFIO_API_KEY")
API_KEY = CONFIGURED_API_KEY or st.session_state.get("api_key", "")
FREE_MAX_PROPERTIES = 10  # The API runs keyless baselines up to this many properties
# "download" (for hosted use) hands each saved scenario to the visitor as a CSV and keeps nothing on the
# server; uploads load it back. The default "file" saves to SCENARIOS_FILE, as suits a local installation.
DOWNLOAD_SCENARIOS = secret("SILFIO_SCENARIO_STORAGE", "file").strip().lower() in (
    "download",
    "session",
)


def session_dir() -> Path:
    """Private scratch folder for this browser session's uploads."""
    if "session_dir" not in st.session_state:
        st.session_state.session_dir = Path(tempfile.mkdtemp(prefix="silfio-"))
    result = st.session_state.session_dir
    return result


def scenarios_file() -> Path:
    """Where saved scenarios are read from: the repo file, or a per-session copy of the visitor's upload."""
    result = session_dir() / "scenarios.csv" if DOWNLOAD_SCENARIOS else SCENARIOS_FILE
    return result


def cancel_run() -> None:
    """Cancel explicitly; ordinary page reruns leave the background request alone."""
    run_id = st.session_state.get("active_run")
    if run_id:
        sc.cancel_run(API_URL, API_KEY, run_id)
        st.session_state.pop("active_run", None)
        st.session_state.pop("run_future", None)
        st.session_state.pop("run_context", None)
        st.session_state["run_cancelled"] = True


def start_model(payload: dict, kind: str) -> None:
    """Keep the request and its result alive independently of Streamlit script reruns."""
    run_id = uuid.uuid4().hex
    st.session_state.active_run = run_id
    st.session_state.run_context = (
        kind,
        hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
    )
    pool = ThreadPoolExecutor(max_workers=1)
    st.session_state.run_future = pool.submit(
        sc.run, API_URL, API_KEY, payload, run_id=run_id
    )
    pool.shutdown(wait=False)


@st.fragment(run_every=3)
def track_model() -> None:
    """Poll unobtrusively; publish completed results only against their original inputs."""
    run_id = st.session_state.get("active_run")
    future = st.session_state.get("run_future")
    if not run_id or future is None:
        return
    kind, fingerprint = st.session_state.run_context
    if future.done():
        try:
            result = future.result()
        except Exception as error:  # noqa: BLE001 - show run failures in the page
            st.session_state.run_error = f"Silfio could not run: {error}"
            st.session_state.pop("active_run", None)
            st.session_state.pop("run_future", None)
            st.rerun()
        assumptions = st.session_state.assumptions
        payload = (
            sc.build_payload(portfolio, programme=programme)
            if kind == "Baseline"
            else sc.build_payload(
                portfolio,
                assumptions["sites"],
                assumptions["countries"],
                programme=programme,
            )
        )
        if (
            hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
            != fingerprint
        ):
            st.caption(
                f"{kind} complete · return to the original portfolio and assumptions to view results."
            )
            return
        st.session_state[f"{kind.lower()}_results"] = result
        st.session_state.view = kind
        st.session_state.pop("active_run", None)
        st.session_state.pop("run_future", None)
        st.session_state.pop("run_error", None)
        st.rerun()
    status = sc.run_status(API_URL, API_KEY, run_id)
    label = f"{kind} running…"
    if status and status.get("status") == "queued":
        label = f"{kind} queued · {status.get('position') or 0} ahead"
    elif status and status.get("progress"):
        label = f"{kind} running · {status['progress']}%"
    st.caption(label)
    st.button("Cancel", key="cancel_active_model", on_click=cancel_run, type="tertiary")


# A resource cache hands back the same frame on every rerun instead of a fresh copy, which
# saves the copy and lets per-session results built from it be reused. Polars frames are
# never changed in place, so sharing one between sessions is safe.
@st.cache_resource(max_entries=8, show_spinner=False)
def load_portfolio(path: str, mtime: float) -> pl.DataFrame:
    result = sc.load_portfolio(path)
    return result


@memo
def checked_programme(portfolio: pl.DataFrame, path: str, mtime: float):
    """The book's policies, checked against every property's policy_ids once per file version."""
    try:
        programme = sc.load_policies(path)
        programme = programme if programme and programme[0] else None
        sc.build_payload(
            portfolio, programme=programme
        )  # checks every property's policy_ids
    except (ValueError, pl.exceptions.PolarsError) as error:
        result = None, error
        return result
    result = programme, None
    return result


UPLOADED = " (uploaded)"
BOOK_SUFFIXES = (
    ".csv",
    ".parquet",
)  # Parquet suits large books: a quarter of the size of the CSV


def book_files() -> dict[str, Path]:
    """Every CSV or Parquet file in the books folder, by file name without the extension, then this
    session's uploads."""
    files = (
        sorted(
            (f for f in BOOKS_DIR.iterdir() if f.suffix.lower() in BOOK_SUFFIXES),
            key=lambda f: f.stem.lower(),
        )
        if BOOKS_DIR.is_dir()
        else []
    )
    session_books = sorted((session_dir() / "books").glob("*.csv"))
    result = {f.stem: f for f in files} | {f.stem: f for f in session_books}
    return result


def policies_file(book: str, path: Path) -> Path | None:
    """This session's uploaded policies for the book, else the book's bundled policies file."""
    for candidate in (
        session_dir() / "policies" / f"{book}.csv",
        path.parent / "policies" / f"{path.stem}.csv",
    ):
        if candidate.exists():
            return candidate
    return None


def take_uploads() -> None:
    """Store newly uploaded properties/policies in this session's folder; never on shared disk."""
    pending = st.session_state.pop("pending_book", None)
    if pending:
        reset_for_new_book()
        st.session_state.book = pending
    upload = st.session_state.get("upload_properties")
    if (
        upload is not None
        and st.session_state.get("taken_properties") != upload.file_id
    ):
        st.session_state.taken_properties = upload.file_id
        try:
            frame = pl.read_csv(upload.getvalue())
            missing = [
                c for c in portfolio_input.BOOK_COLUMNS if c not in frame.columns
            ]
            if missing:
                raise ValueError(f"missing column(s) {', '.join(missing)}")
        except (ValueError, pl.exceptions.PolarsError) as error:
            st.session_state.upload_error = f"Could not read {upload.name}: {error}"
        else:
            folder = session_dir() / "books"
            folder.mkdir(exist_ok=True)
            stem = (
                "".join(
                    c if c.isalnum() or c in "-_ " else "_"
                    for c in Path(upload.name).stem
                )
                or "portfolio"
            )
            (folder / f"{stem}{UPLOADED}.csv").write_bytes(upload.getvalue())
            reset_for_new_book()
            st.session_state.book = stem + UPLOADED
            st.session_state.pop("upload_error", None)
    upload = st.session_state.get("upload_policies")
    if upload is not None and st.session_state.get("taken_policies") != upload.file_id:
        st.session_state.taken_policies = (
            upload.file_id
        )  # applies to the book selected when uploaded
        try:
            sc.load_policies(upload.getvalue())
        except (ValueError, pl.exceptions.PolarsError) as error:
            st.session_state.upload_error = f"Could not read {upload.name}: {error}"
        else:
            folder = session_dir() / "policies"
            folder.mkdir(exist_ok=True)
            (folder / f"{st.session_state.get('book')}.csv").write_bytes(
                upload.getvalue()
            )
            for key in ("baseline_results", "scenario_results", "run_error"):
                st.session_state.pop(key, None)
            st.session_state.pop("upload_error", None)


def reset_for_new_book() -> None:
    """Assumptions, edits and results belong to one book, so a new book starts clean."""
    for key in (
        "assumptions",
        "baseline_results",
        "scenario_results",
        "countries_editor",
        "scenario_save_name",
        "view",
        "run_requested",
        "baseline_requested",
        "run_error",
    ):
        st.session_state.pop(key, None)
    scenario_ui.clear_site_editors()


take_uploads()
books = book_files()
if st.session_state.get("book") not in books:
    reset_for_new_book()
    st.session_state.book = None


with st.sidebar:
    st.title("Silfio")
    # Render the key box on every run unless a key is configured: a widget skipped for one run
    # loses its value, and a sidebar that changes shape resets the tabs below it.
    if not CONFIGURED_API_KEY:
        API_KEY = st.text_input(
            "Silfio API key",
            type="password",
            key="api_key",
            help=f"Optional for a baseline of up to {FREE_MAX_PROPERTIES} properties. "
            "Scenario testing and larger portfolios need a key.",
        )
    st.selectbox(
        "Portfolio",
        [None, *books],
        format_func=lambda name: "Add your locations" if name is None else name,
        key="book",
        on_change=reset_for_new_book,
    )

if st.session_state.book is None:
    portfolio_input.location_entry(
        session_dir() / "books", FREE_MAX_PROPERTIES, bool(API_KEY)
    )
    st.stop()

book_path = books[st.session_state.book]
try:
    portfolio = load_portfolio(str(book_path), book_path.stat().st_mtime)
    missing = [c for c in portfolio_input.BOOK_COLUMNS if c not in portfolio.columns]
    if missing:
        raise ValueError(f"missing column(s) {', '.join(missing)}")
except (
    OSError,
    ValueError,
    pl.exceptions.PolarsError,
) as error:  # a bad file should not hide the other books
    portfolio = None
    book_error = error
programme, programme_error = None, None
policy_path = policies_file(st.session_state.book, book_path)
if policy_path is not None and portfolio is not None:
    try:
        programme, programme_error = checked_programme(
            portfolio, str(policy_path), policy_path.stat().st_mtime
        )
    except OSError as error:
        programme, programme_error = None, error
treaties = programme[1] if programme else []


if portfolio is None:
    with st.sidebar:
        portfolio_input.portfolio_upload()
    st.error(f"Could not read {book_path.name}: {book_error}")
    st.stop()
countries = tuple(sorted(portfolio["iso3"].unique()))

by_country = portfolio.group_by("iso3").agg(pl.len().alias("sites")).sort("iso3")
# Preserve assumptions and results from browser sessions opened before the migration.
# Only rebuild when a frame needs converting, so results keep their identity across reruns.
for state_key in ("assumptions", "scenario_results"):
    if state_key in st.session_state and not all(
        isinstance(frame, pl.DataFrame)
        for frame in st.session_state[state_key].values()
    ):
        st.session_state[state_key] = {
            name: frame if isinstance(frame, pl.DataFrame) else pl.from_dataframe(frame)
            for name, frame in st.session_state[state_key].items()
        }
if "assumptions" not in st.session_state:
    st.session_state.assumptions = {
        "countries": by_country.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("onset_pct"),
            pl.lit(None, dtype=pl.Float64).alias("damage_pct"),
        ),
        "sites": portfolio.select(
            "property_name_or_address", "iso3", "occupancy", "value", "currency"
        ).with_columns(
            pl.lit(None, dtype=pl.Float64).alias("location_factor"),
            pl.lit(None, dtype=pl.Float64).alias("occupancy_factor"),
            pl.lit(None, dtype=pl.Float64).alias("standalone_probability_pct"),
        ),
    }

# Refresh input display metadata for sessions created before currency labels were added.
if "currency" not in st.session_state.assumptions["sites"].columns:
    st.session_state.assumptions["sites"] = st.session_state.assumptions["sites"].join(
        portfolio.select("property_name_or_address", "currency"),
        on="property_name_or_address",
        how="left",
    )
    scenario_ui.clear_site_editors()
if "value" in st.session_state.assumptions["countries"].columns:
    st.session_state.assumptions["countries"] = st.session_state.assumptions[
        "countries"
    ].drop("value")
    st.session_state.pop("countries_editor", None)

# Remove the retired selector from assumptions saved by an older browser session.
if "conflict_type" in st.session_state.assumptions["countries"].columns:
    st.session_state.assumptions["countries"] = st.session_state.assumptions[
        "countries"
    ].drop("conflict_type")
    st.session_state.pop("countries_editor", None)
    st.session_state.pop("scenario_results", None)


with st.sidebar:
    tab_book, tab_scenario = st.tabs(
        ["Baseline", "Scenario"], key="sidebar_tab", on_change="rerun"
    )
    with tab_book:
        if st.button("Edit portfolio", width="stretch"):
            portfolio_input.edit_portfolio(book_path, policy_path, session_dir())
        exposure_summary = st.empty()
        st.caption(f"{len(portfolio):,} sites · {len(countries)} countries")
        if programme:
            n = len(programme[0])
            st.caption(
                f"{n} {'policy' if n == 1 else 'policies'}"
                + (
                    " · " + "; ".join(sc.treaty_label(t) for t in treaties)
                    if treaties
                    else ""
                )
            )
        else:
            st.caption("No policies: ground-up only")
        if programme_error:
            st.warning(f"Policies not used: {programme_error}")
        baseline_requested = st.button(
            "Run baseline",
            type="primary",
            width="stretch",
            disabled=bool(st.session_state.get("active_run")),
        )
        portfolio_input.portfolio_upload()
    with tab_scenario:
        scenario_requested, scenario_status = scenario_ui.controls(
            scenarios_file(), DOWNLOAD_SCENARIOS
        )

# Reserve the same map position on every rerun so React keeps its viewport alive.
summary_area = st.container()
if st.session_state.pop("run_cancelled", False):
    st.info("Run cancelled.")
map_area = (
    st.container()
)  # Do not emit an empty element that unmounts the map during a run.
details_area = st.container()
st.caption("Data is processed on request and is not stored.")

if baseline_requested or scenario_requested:
    st.session_state.pop("run_error", None)
    if not API_KEY and scenario_requested:
        st.session_state.run_error = "Scenario testing needs a Silfio API key. Enter one in the sidebar, then press Run scenario."
    elif not API_KEY and portfolio.height > FREE_MAX_PROPERTIES:
        st.session_state.run_error = (
            f"This book has {portfolio.height} properties. Without an API key, baselines are limited to "
            f"{FREE_MAX_PROPERTIES} properties. Enter a Silfio API key in the sidebar, or choose a smaller book."
        )
    else:
        try:
            if baseline_requested:
                payload = sc.build_payload(portfolio, programme=programme)
                start_model(payload, "Baseline")
            if scenario_requested:
                assumptions = st.session_state.assumptions
                payload = sc.build_payload(
                    portfolio,
                    assumptions["sites"],
                    assumptions["countries"],
                    programme=programme,
                )
                start_model(payload, "Scenario")
            st.rerun()
        except Exception as error:  # noqa: BLE001 - keep the UI up if a run fails
            st.session_state.run_error = f"Silfio could not run: {error}"

with st.sidebar:
    track_model()

if "scenario_results" not in st.session_state:
    scenario_status.caption("Not run.")
else:
    scenario_status.caption("Results available.")

# Render after processing a run so the sidebar updates immediately with its USD values.
with exposure_summary.container():
    results_ui.exposure(portfolio)

results_ui.render(
    portfolio, programme, API_URL, API_KEY, summary_area, map_area, details_area
)
