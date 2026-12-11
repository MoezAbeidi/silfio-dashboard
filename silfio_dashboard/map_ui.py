"""Portfolio maps, theatre layers and geographic display helpers."""

import hashlib
import json
import os
import tempfile
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl
import pydeck as pdk
import streamlit as st

from silfio_dashboard import silfio_client as sc
from silfio_dashboard.session_memo import memo
from silfio_dashboard.ui_format import money

HERE = Path(__file__).resolve().parent.parent
STATIC = HERE / "static"
LAST_VERSION = HERE / ".streamlit" / "theatres-version"
PALETTE = np.array(
    [
        [11, 61, 145],
        [0, 100, 200],
        [156, 195, 238],
        [246, 205, 184],
        [235, 104, 52],
        [165, 48, 12],
    ],
    dtype=float,
)
# Loss cost, as in the model overview deck: blue below about 1 bps, orange above about 2 bps
SITE_PALETTE = np.array(
    [
        [42, 107, 196],
        [141, 184, 234],
        [220, 214, 214],
        [242, 162, 127],
        [226, 100, 58],
        [168, 52, 26],
    ],
    dtype=float,
)
SITE_STOPS = np.array([0.0, 0.16, 0.30, 0.50, 0.78, 1.0])
BPS_RANGE = (0.1, 200.0)
SHARE_RANGE = (0.001, 0.5)
LABEL_MIN_SHARE = 0.05
MAP_SITES_LIMIT = 5_000
CELL_SIZES_DEG = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0)


@st.cache_data(ttl=600, show_spinner=False)
def theatres_version(api_url: str, api_key: str) -> str:
    """The API's theatre version: a few bytes, checked at most every ten minutes and
    again whenever a run is started. Falls back to the last version seen, so saved
    theatres still show if the API cannot be reached."""
    try:
        version = sc.theatres_version(api_url, api_key)
    except Exception:
        if LAST_VERSION.exists():
            result = LAST_VERSION.read_text().strip()
            return result
        raise
    LAST_VERSION.write_text(version)
    return version


# Saved on disk per version, so a restart or a new day downloads nothing unless the
# API's theatre data has actually changed (a deploy, or the daily ongoing shares).
@st.cache_data(show_spinner="Downloading theatres…", persist="disk", max_entries=8)
def fetch_theatres(
    countries: tuple[str, ...], version: str, api_url: str, api_key: str
) -> tuple[list, pl.DataFrame]:
    """Outlines and shares from the API for one theatre version."""
    table = sc.theatres(api_url, api_key, countries)
    rings = table.column("polygon").to_pylist()
    ongoing = table.column("ongoing").to_pylist()
    t = pl.from_arrow(table.drop(["polygon", "ongoing"]))
    t = t.with_columns(
        pl.Series(
            "ongoing_share",
            [
                np.mean([o["share"] for o in o_list]) if o_list else None
                for o_list in ongoing
            ],
            dtype=pl.Float64,
        )
    )
    t = t.with_columns(
        pl.Series(
            "ongoing_text",
            [
                (
                    "; ".join(
                        f"ongoing conflict {o['conflict_id']}: {o['share']:.1%}"
                        for o in o_list
                    )
                    if o_list
                    else ""
                )
                for o_list in ongoing
            ],
        )
    )
    result = rings, t
    return result


@st.cache_data(max_entries=16)
def theatre_layers(
    countries: tuple[str, ...],
    version: str,
    ongoing: bool,
    label_min: float,
    scenario_shares: pl.DataFrame | None = None,
    subthreshold: bool = False,
    *,
    api_url: str,
    api_key: str,
) -> tuple[str, list[dict], pl.DataFrame]:
    """Polygon file URL, share labels and centres, shaded by a new conflict's split or,
    where a conflict is under way, the split the model uses if it continues.

    The outlines run to megabytes for a global book, so they go to a static file the
    browser fetches once; reruns then send only its URL."""
    rings, t = fetch_theatres(countries, version, api_url, api_key)
    t = sc.display_theatres(t, scenario_shares, ongoing, subthreshold)
    label = [
        (
            f"{iso3} theatre: {shown:.1%} of sub-threshold incidents"
            if subthreshold
            else (
                f"{iso3} theatre: {s:.1%} of fighting in this scenario"
                if sc._float_or_none(s) is not None
                else f"{iso3} theatre: {p:.1%} of a new conflict's fighting"
                + (f"; {o}" if o else "")
            )
        )
        for iso3, p, o, s, shown in zip(
            t["iso3"], t["share"], t["ongoing_text"], t["scenario_share"], t["shown"]
        )
    ]
    colour = ramp(t["shown"].to_numpy(), SHARE_RANGE, PALETTE[3:], alpha=150)
    polygons = [
        {"polygon": r, "colour": c, "label": name}
        for r, c, name in zip(rings, colour, label)
    ]
    url = static_json("theatres", polygons)
    first = (
        t.select(pl.struct("iso3", "theatre_id").is_first_distinct())
        .to_series()
        .to_numpy()
    )
    centres = t.filter(first).select(
        "iso3", "theatre_id", "shown", "latitude", "longitude"
    )
    big = first & (t["shown"].to_numpy() >= label_min)
    labels = [
        {
            "position": [lon, lat],
            "text": f"{p:.0%}" if p >= 0.1 else f"{p:.1%}",
            "label": text,
        }
        for p, lat, lon, text in zip(
            t["shown"].filter(big),
            t["latitude"].filter(big),
            t["longitude"].filter(big),
            np.array(label)[big],
        )
    ]
    result = url, labels, centres
    return result


def static_json(prefix: str, data) -> str:
    """URL of a static JSON file holding `data`, named by its hash; files with the same
    prefix left untouched for a day are cleared."""
    body = json.dumps(data, separators=(",", ":"))
    name = f"{prefix}-{hashlib.sha1(body.encode()).hexdigest()[:16]}.json"
    STATIC.mkdir(exist_ok=True)
    for old in STATIC.glob(f"{prefix}-*.json"):
        if old.name != name and time.time() - old.stat().st_mtime > 86_400:
            old.unlink(missing_ok=True)
    if not (STATIC / name).exists():
        # Write then rename, so a visitor never fetches a file another session is still writing.
        with tempfile.NamedTemporaryFile(
            "w", dir=STATIC, suffix=".tmp", delete=False
        ) as handle:
            handle.write(body)
        os.replace(handle.name, STATIC / name)
    result = f"app/static/{name}"
    return result


@st.cache_data(max_entries=8)
def theatre_borders(
    countries: tuple[str, ...], version: str, api_url: str, api_key: str
) -> list[dict]:
    """Country borders traced from the theatre outlines, so they line up with the
    theatres: an edge two theatres of the same country share is internal, and the edges
    left over run along the border."""
    rings, t = fetch_theatres(countries, version, api_url, api_key)
    codes = t["iso3"].to_list()

    def edge(code, a, b):
        result = (code, *sorted((tuple(a), tuple(b))))
        return result

    seen = {}
    for code, polygon in zip(codes, rings):
        for ring in polygon:
            for a, b in pairwise(ring):
                key = edge(code, a, b)
                seen[key] = seen.get(key, 0) + 1
    paths = []
    for code, polygon in zip(codes, rings):
        for ring in polygon:
            path = []
            for a, b in pairwise(ring):
                if seen[edge(code, a, b)] == 1:
                    path = path or [a]
                    path.append(b)
                elif path:
                    paths.append({"path": path})
                    path = []
            if path:
                paths.append({"path": path})
    return paths


def ramp(
    values: np.ndarray,
    bounds: tuple[float, float],
    palette: np.ndarray,
    alpha: int,
    stops: np.ndarray | None = None,
) -> list[list[int]]:
    """Log-scale colour ramp over `palette`, clipped to `bounds`, with optional colour positions."""
    missing = ~np.isfinite(values)
    values = np.where(missing, bounds[0], values)
    lo, hi = np.log10(bounds)
    t = (np.log10(np.clip(values, *bounds)) - lo) / (hi - lo)
    if stops is not None:
        t = np.interp(t, stops, np.arange(len(palette)))
    else:
        t = t * (len(palette) - 1)
    i = np.minimum(t.astype(int), len(palette) - 2)
    rgb = palette[i] + (palette[i + 1] - palette[i]) * (t - i)[:, None]
    colours = np.column_stack([rgb.round(), np.full(len(values), alpha)]).astype(int)
    colours[missing] = [150, 150, 150, alpha]
    result = colours.tolist()
    return result


def site_theatre_share(sites: pl.DataFrame, centres: pl.DataFrame | None) -> np.ndarray:
    """Share of the country's fighting in each site's theatre: the nearest centre in
    its own country, as the model assigns it."""
    share = np.full(len(sites), np.nan)
    if centres is None or centres.is_empty() or sites.is_empty():
        return share
    # Group rows by country once, rather than scanning every site for every country.
    rows = sites.select("iso3").with_row_index("row").group_by("iso3").agg("row")
    by_country = centres.partition_by(
        "iso3", as_dict=True, include_key=False, maintain_order=True
    )
    all_lat = np.radians(sites["latitude"].to_numpy())
    all_lon = np.radians(sites["longitude"].to_numpy())
    for iso3, idx in rows.iter_rows():
        c = by_country.get((iso3,))
        if c is None:
            continue
        idx = np.asarray(idx)
        lat1, lon1 = all_lat[idx, None], all_lon[idx, None]
        lat2, lon2 = np.radians(c["latitude"].to_numpy()[None, :]), np.radians(
            c["longitude"].to_numpy()[None, :]
        )
        h = (
            np.sin((lat2 - lat1) / 2) ** 2
            + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
        )
        share[idx] = c["shown"].to_numpy()[h.argmin(axis=1)]
    return share


def map_cells(sites: pl.DataFrame) -> pl.DataFrame:
    """Sites grouped into grid cells, the finest that leaves at most MAP_SITES_LIMIT of them:
    site count, total value and loss, the cell's average position and its key (size, row, col).
    """
    cells = sites
    for size in CELL_SIZES_DEG:
        cells = (
            sites.group_by(
                (pl.col("latitude") / size).floor().alias("row"),
                (pl.col("longitude") / size).floor().alias("col"),
            )
            .agg(
                pl.len().alias("sites"),
                pl.col("iso3").mode().first(),
                *(
                    pl.col(c).sum()
                    for c in ("value_usd", "expected_loss")
                    if c in sites.columns
                ),
                pl.col("latitude").mean(),
                pl.col("longitude").mean(),
            )
            .with_columns(pl.concat_list(pl.lit(size), "row", "col").alias("cell"))
            .drop("row", "col")
        )
        if cells.height <= MAP_SITES_LIMIT:
            break
    if "expected_loss" in cells.columns:
        cells = cells.with_columns(
            pl.when(pl.col("value_usd") > 0)
            .then(pl.col("expected_loss") / pl.col("value_usd") * 1e4)
            .alias("bps")
        )
    return cells


def expand_cell() -> None:
    """Focus the map on the grid cell just clicked; a single site has no cell to expand."""
    picked = (
        st.session_state["site_map"].selection["objects"].get("portfolio-locations", [])
    )
    if picked and picked[0].get("cell"):
        st.session_state["map_focus"] = picked[0]["cell"]


def focus_key() -> tuple | None:
    """The grid cell last clicked on the map, as (size, row, col), or None."""
    focus = st.session_state.get("map_focus")
    result = tuple(focus) if isinstance(focus, list) and len(focus) == 3 else None
    return result


_CLICKED = object()


def focused(frame: pl.DataFrame, focus=_CLICKED) -> pl.DataFrame:
    """The sites in the grid cell last clicked on the map (or in `focus`), or all of them."""
    focus = focus_key() if focus is _CLICKED else focus
    if focus is None:
        return frame
    size, row, col = focus
    result = frame.filter(
        ((pl.col("latitude") / size).floor() == row)
        & ((pl.col("longitude") / size).floor() == col)
    )
    return result


@memo
def focused_cells(
    sites: pl.DataFrame, focus: tuple | None
) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """The sites to show and, when there are too many to draw one by one, their grid cells;
    worked out once per book, result and clicked cell rather than on every rerun."""
    shown = focused(sites, focus)
    result = shown, map_cells(shown) if shown.height > MAP_SITES_LIMIT else None
    return result


site_results = memo(sc.site_results)


def fit_view(points: pl.DataFrame) -> pdk.ViewState:
    """Frame every point, from one city up to a global book."""
    if points.height > MAP_SITES_LIMIT:
        points = points.sample(MAP_SITES_LIMIT, seed=0)
    view = pdk.data_utils.compute_view(
        points.select("longitude", "latitude").rows(), view_proportion=1
    )
    view.min_zoom = 1.0  # Keep interactive zoom within the full-world view.
    view.zoom = float(min(max(view.zoom - 0.3, view.min_zoom), 6.0))
    return view


def review(portfolio: pl.DataFrame, map_area):
    shown, cells = focused_cells(portfolio, focus_key())
    if cells is not None:
        biggest = cells["sites"].max()
        locations = [
            {
                "position": [lon, lat],
                "radius": 4 + 8 * np.sqrt(n / biggest),
                "colour": [125, 135, 150, 220],
                "label": f"{n:,} sites · {iso3}\nClick to show these sites",
                "cell": cell,
            }
            for n, iso3, lat, lon, cell in cells.select(
                "sites", "iso3", "latitude", "longitude", "cell"
            ).rows()
        ]
    else:
        locations = [
            {
                "position": [row["longitude"], row["latitude"]],
                "radius": 7,
                "colour": [125, 135, 150, 220],
                "label": (
                    f"{row['property_name_or_address']} · {row['iso3']}\n"
                    f"Insured value: {row['value']:,.0f} {row['currency']}\n"
                    "Loss cost: not calculated"
                ),
            }
            for row in shown.iter_rows(named=True)
        ]
    if "map_focus" in st.session_state:
        map_area.button(
            "Show the whole book",
            on_click=lambda: st.session_state.pop("map_focus", None),
        )
    map_area.pydeck_chart(
        pdk.Deck(
            map_style="light",
            initial_view_state=fit_view(shown),
            layers=[
                pdk.Layer(
                    "ScatterplotLayer",
                    locations,
                    id="portfolio-locations",
                    transitions={"getFillColor": 600, "getRadius": 600},
                    get_position="position",
                    get_radius="radius",
                    radius_units='"pixels"',
                    get_fill_color="colour",
                    get_line_color=[255, 255, 255],
                    line_width_min_pixels=1,
                    stroked=True,
                    pickable=True,
                )
            ],
            tooltip={"text": "{label}"},
        ),
        height=560,
        key="site_map",
        on_select=expand_cell,
        selection_mode="single-object",
    )
    result = shown, cells
    return result


def results(
    portfolio,
    tables,
    scenario_shares,
    show_theatres,
    right,
    summary_area,
    map_area,
    api_url,
    api_key,
):
    countries = tuple(sorted(portfolio["iso3"].unique()))
    ongoing_view = subthreshold_view = False

    def theatre_data():
        """Theatre polygons, labels and centres; empty when the API cannot supply them."""
        nonlocal ongoing_view, subthreshold_view
        try:
            version = theatres_version(api_url, api_key)
            if show_theatres:
                has_ongoing = (
                    fetch_theatres(countries, version, api_url, api_key)[1][
                        "ongoing_share"
                    ]
                    .is_not_null()
                    .any()
                )
                choices = (
                    ["New conflict"]
                    + (["Ongoing conflicts"] if has_ongoing else [])
                    + ["Sub-threshold"]
                )
                split = right.selectbox("Theatre split", choices)
                ongoing_view, subthreshold_view = (
                    split == "Ongoing conflicts",
                    split == "Sub-threshold",
                )
            found = theatre_layers(
                countries,
                version,
                ongoing_view,
                LABEL_MIN_SHARE,
                scenario_shares,
                subthreshold_view,
                api_url=api_url,
                api_key=api_key,
            )
            polygons_file = HERE / found[0].removeprefix("app/")
            try:
                os.utime(
                    polygons_file
                )  # mark as in use, so other sessions' cleanup keeps it
            except FileNotFoundError:
                theatre_layers.clear()  # file cleared since it was cached
                found = theatre_layers(
                    countries,
                    version,
                    ongoing_view,
                    LABEL_MIN_SHARE,
                    scenario_shares,
                    subthreshold_view,
                    api_url=api_url,
                    api_key=api_key,
                )
            return found
        except Exception as error:  # noqa: BLE001 - the map works without theatres
            if show_theatres:
                summary_area.warning(f"Theatres unavailable: {error}")
            result = None, [], None
            return result

    # With theatres off, draw the map first and fetch theatre shares for the tables afterwards.
    polygons, share_labels, centres = (
        theatre_data() if show_theatres else (None, [], None)
    )
    base = site_results(portfolio, tables)
    sites = base.with_columns(
        pl.Series("theatre_share", site_theatre_share(base, centres))
    )
    theatre_measure = "sub-threshold incidents" if subthreshold_view else "fighting"
    # A clicked grid cell expands into its own sites, regrouped only if it still holds too many
    focus = st.session_state.get("map_focus")
    shown = focused(sites)
    cells = focused_cells(base, focus_key())[1]
    points = shown if cells is None else cells
    usd_sizes = points["value_usd"].fill_null(0.0).to_numpy()
    radius = (
        5 + 9 * np.sqrt(usd_sizes / usd_sizes.max())
        if usd_sizes.max() > 0
        else np.full(len(points), 5.0)
    )
    colours = ramp(
        points["bps"].to_numpy(), BPS_RANGE, SITE_PALETTE, alpha=220, stops=SITE_STOPS
    )
    if cells is None:
        site_data = [
            {
                "position": [lon, lat],
                "radius": r,
                "colour": c,
                "label": (
                    f"{name}: {bps:,.1f} bps"
                    if bps is not None
                    else f"{name}: loss cost unavailable"
                )
                + ("" if np.isnan(s) else f" · theatre {s:.1%} of {theatre_measure}"),
            }
            for name, lon, lat, r, c, bps, s in zip(
                shown["property_name_or_address"],
                shown["longitude"],
                shown["latitude"],
                radius,
                colours,
                shown["bps"],
                shown["theatre_share"],
            )
        ]
    else:
        site_data = [
            {
                "position": [lon, lat],
                "radius": r,
                "colour": c,
                "label": f"{n:,} sites · {iso3} · {money(value or 0.0)} · "
                + (f"{bps:,.1f} bps" if bps is not None else "loss cost unavailable")
                + " · click to expand",
                "cell": cell,
            }
            for n, iso3, lon, lat, value, bps, r, c, cell in zip(
                cells["sites"],
                cells["iso3"],
                cells["longitude"],
                cells["latitude"],
                cells["value_usd"],
                cells["bps"],
                radius,
                colours,
                cells["cell"].to_list(),
            )
        ]

    layers = []
    if show_theatres and polygons:
        layers += [
            pdk.Layer(
                "PolygonLayer",
                polygons,
                get_polygon="polygon",
                get_fill_color="colour",
                get_line_color=[255, 255, 255, 200],
                line_width_min_pixels=0.5,
                stroked=True,
                pickable=True,
            ),
            pdk.Layer(
                "PathLayer",
                static_json(
                    "borders",
                    theatre_borders(
                        countries, theatres_version(api_url, api_key), api_url, api_key
                    ),
                ),
                get_path="path",
                get_color=[11, 22, 48, 180],
                width_min_pixels=1.2,
                pickable=False,
            ),
            pdk.Layer(
                "TextLayer",
                share_labels,
                get_position="position",
                get_text="text",
                get_size=11,
                get_color=[11, 22, 48],
                font_weight=600,
                background=True,
                get_background_color=[255, 255, 255, 210],
                background_padding=[3, 1],
                pickable=True,
            ),
        ]
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            site_data,
            id="portfolio-locations",
            transitions={"getFillColor": 600, "getRadius": 600},
            get_position="position",
            get_radius="radius",
            radius_units='"pixels"',
            get_fill_color="colour",
            get_line_color=[11, 22, 48],
            line_width_min_pixels=1,
            stroked=True,
            pickable=True,
        )
    )

    if focus is not None:
        map_area.button(
            "Show the whole book",
            on_click=lambda: st.session_state.pop("map_focus", None),
        )
    map_area.pydeck_chart(
        pdk.Deck(
            map_style="light",
            initial_view_state=fit_view(shown),
            layers=layers,
            tooltip={"text": "{label}"},
        ),
        height=560,
        key="site_map",
        on_select=expand_cell,
        selection_mode="single-object",
    )
    if not show_theatres:
        centres = theatre_data()[2]
        sites = sites.with_columns(
            pl.Series("theatre_share", site_theatre_share(sites, centres))
        )
    caption = "Size: insured value. Colour: loss cost, 0.1–200+ bps."
    if cells is not None:
        caption = (
            f"{shown.height:,} sites grouped into {cells.height:,} grid cells; click a cell to see its sites. "
            "Size: total insured value. Colour: the cell's combined loss cost, 0.1–200+ bps."
        )
    if focus is not None:
        caption = f"Showing the {shown.height:,} sites in the selected cell. " + caption
    caption += " A loss cost of 0 means no simulated loss in 10,000 years: below the simulation's resolution, not zero risk."
    if show_theatres:
        caption += f" Shading: theatre share of {theatre_measure}."
    result = sites, shown, caption, theatre_measure
    return result
