"""Scenario assumptions, saved scenarios and sidebar controls."""

import os
import re
import tempfile
from pathlib import Path

import polars as pl
import streamlit as st

from silfio_dashboard import scenario_store
from silfio_dashboard import silfio_client as sc

EDIT_ROWS_LIMIT = 5_000
SITE_OVERRIDES = ("standalone_probability_pct", "location_factor", "occupancy_factor")


def clear_site_editors() -> None:
    """Edits in a sites table are kept by row position, so they must go when its rows change."""
    for key in [k for k in st.session_state if str(k).startswith("sites_editor")]:
        st.session_state.pop(key)


@st.dialog("Scenario assumptions", width="large")
def edit_assumptions(path: Path, download: bool) -> None:
    st.caption("Blank cells keep the model assumption.")
    current = st.session_state.assumptions
    tab_countries, tab_sites = st.tabs(["Countries", "Sites"])
    with tab_countries:
        countries_edit = st.data_editor(
            current["countries"].to_arrow(),
            hide_index=True,
            width="stretch",
            height=min(38 + 35 * len(current["countries"]), 520),
            disabled=["iso3", "sites"],
            column_config={
                "iso3": "Country",
                "sites": st.column_config.NumberColumn("Sites"),
                "onset_pct": st.column_config.NumberColumn(
                    "Onset %", min_value=0, max_value=100
                ),
                "damage_pct": st.column_config.NumberColumn(
                    "Damage %", min_value=0, max_value=100
                ),
            },
            key="countries_editor",
        )
    with tab_sites:
        sites = current["sites"].with_row_index("row")
        query = ""
        if sites.height > EDIT_ROWS_LIMIT:
            # Large books: edit the sites a search finds, plus every site already overridden
            query = st.text_input(
                "Find sites",
                placeholder="Part of a name or address, or a country code",
                key="sites_query",
            ).strip()
            match = pl.any_horizontal(pl.col(SITE_OVERRIDES).is_not_null())
            if query:
                match = (
                    match
                    | pl.col("property_name_or_address").str.contains(
                        f"(?i){re.escape(query)}"
                    )
                    | (pl.col("iso3") == query.upper())
                )
            sites = sites.filter(match)
            if sites.height > EDIT_ROWS_LIMIT:
                st.caption(
                    f"Showing the first {EDIT_ROWS_LIMIT:,} of {sites.height:,} matches; narrow the search."
                )
                sites = sites.head(EDIT_ROWS_LIMIT)
            st.caption(
                "Apply changes before searching for other sites. Overridden sites always stay listed."
            )
        edited = st.data_editor(
            sites.to_arrow(),
            column_order=[
                "property_name_or_address",
                "iso3",
                "occupancy",
                "value",
                "currency",
                "standalone_probability_pct",
                "location_factor",
                "occupancy_factor",
            ],
            hide_index=True,
            width="stretch",
            height=min(38 + 35 * max(sites.height, 1), 520),
            disabled=[
                "property_name_or_address",
                "iso3",
                "occupancy",
                "value",
                "currency",
            ],
            column_config={
                "property_name_or_address": "Site",
                "iso3": "Country",
                "occupancy": "Occupancy",
                "value": st.column_config.NumberColumn(
                    "Insured value (original currency)", format="%,.0f"
                ),
                "standalone_probability_pct": st.column_config.NumberColumn(
                    "Annual targeted-strike probability override (%)",
                    min_value=0,
                    max_value=100,
                    help="Replaces the modelled sub-threshold probability; 0 disables it",
                ),
                "location_factor": st.column_config.NumberColumn(
                    "Location ×",
                    min_value=0,
                    max_value=100,
                    help="Relative to the country average",
                ),
                "occupancy_factor": st.column_config.NumberColumn(
                    "Occupancy ×",
                    min_value=0,
                    max_value=100,
                    help="Relative to residential",
                ),
            },
            key=f"sites_editor_{query}",
        )
        sites_edit = (
            current["sites"]
            .with_row_index("row")
            .update(
                pl.from_arrow(edited).select("row", *SITE_OVERRIDES),
                on="row",
                include_nulls=True,
            )
            .drop("row")
            .to_arrow()
        )
    st.divider()
    scenario_name = st.text_input("Scenario name", key="scenario_save_name")
    if download:
        scenario_download(scenario_name, countries_edit, sites_edit)
    else:
        st.caption("Saving under an existing name replaces it.")
    if not download and st.button("Save scenario to file", width="stretch"):
        try:
            scenario_store.save(
                path,
                scenario_name,
                {
                    "countries": pl.from_arrow(countries_edit),
                    "sites": pl.from_arrow(sites_edit),
                },
            )
        except (OSError, ValueError) as error:
            st.error(f"Could not save scenario: {error}")
        else:
            st.success(f"Saved {scenario_name.strip()} to {path.name}.")
    apply, cancel = st.columns(2)
    if apply.button("Apply changes", type="primary", width="stretch"):
        st.session_state.assumptions = {
            "countries": pl.from_arrow(countries_edit),
            "sites": pl.from_arrow(sites_edit),
        }
        clear_site_editors()
        st.session_state.pop("scenario_results", None)
        st.session_state.pop("run_error", None)
        st.rerun()
    if cancel.button("Cancel", width="stretch"):
        clear_site_editors()
        st.rerun()


def scenario_download(name: str, countries_edit, sites_edit) -> None:
    """Hosted mode: the save button downloads the scenario as CSV; nothing is stored on the server."""
    data, error = b"", None
    if name.strip():
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scenario.csv"
            try:
                scenario_store.save(
                    path,
                    name,
                    {
                        "countries": pl.from_arrow(countries_edit),
                        "sites": pl.from_arrow(sites_edit),
                    },
                )
                data = path.read_bytes()
            except (OSError, ValueError) as err:
                error = err
    if error:
        st.error(f"Could not save scenario: {error}")
    filename = (
        "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip())
        or "scenario"
    )
    st.download_button(
        "Save scenario (download CSV)",
        data,
        file_name=f"{filename}.csv",
        mime="text/csv",
        on_click="ignore",
        disabled=not data,
        help=None if data else "Enter a scenario name first.",
        width="stretch",
    )


def scenario_upload(path: Path) -> None:
    """Hosted mode: load scenarios from a CSV saved earlier; it is kept only for this browser session."""
    upload = st.file_uploader(
        "Load scenarios from CSV", type="csv", key="scenarios_upload"
    )
    if (
        upload is not None
        and st.session_state.get("scenarios_uploaded") != upload.file_id
    ):
        candidate = path.with_name("upload.csv")
        candidate.write_bytes(upload.getvalue())
        try:
            scenario_store.load(candidate)
        except (OSError, ValueError) as error:
            candidate.unlink(missing_ok=True)
            st.error(f"Could not read that file: {error}")
        else:
            os.replace(candidate, path)
            st.session_state.scenarios_uploaded = upload.file_id
            st.rerun()


def assumption_lines(assumptions: dict[str, pl.DataFrame]) -> list[str]:
    lines = []
    for r in assumptions["countries"].iter_rows(named=True):
        parts = []
        if sc._float_or_none(r["onset_pct"]) is not None:
            parts.append(f"onset {r['onset_pct']:g}%")
        if sc._float_or_none(r["damage_pct"]) is not None:
            parts.append(f"damage {r['damage_pct']:g}%")
        if parts:
            lines.append(f"**{r['iso3']}**: " + ", ".join(parts))
    overrides = ("location_factor", "occupancy_factor", "standalone_probability_pct")
    sites = assumptions["sites"].filter(
        pl.any_horizontal(pl.col(c).fill_nan(None).is_not_null() for c in overrides)
    )
    for r in sites.iter_rows(named=True):
        parts = []
        if sc._float_or_none(r["location_factor"]) is not None:
            parts.append(f"location ×{r['location_factor']:g}")
        if sc._float_or_none(r["occupancy_factor"]) is not None:
            parts.append(f"occupancy ×{r['occupancy_factor']:g}")
        if sc._float_or_none(r["standalone_probability_pct"]) is not None:
            parts.append(
                f"targeted-strike probability {r['standalone_probability_pct']:g}% annually"
            )
        if parts:
            lines.append(f"**{r['property_name_or_address']}**: " + ", ".join(parts))
    return lines


def controls(path: Path, download: bool):
    if st.button("Edit assumptions", width="stretch"):
        edit_assumptions(path, download)
    lines = assumption_lines(st.session_state.assumptions)
    if lines:
        st.markdown("\n".join(f"- {line}" for line in lines))
    else:
        st.caption("No overrides set.")
    if lines and st.button("Clear scenario", width="stretch"):
        del st.session_state.assumptions
        st.session_state.pop("scenario_results", None)
        st.session_state.pop("run_error", None)
        st.rerun()

    scenario_requested = st.button(
        "Run scenario",
        type="primary",
        width="stretch",
        disabled=bool(st.session_state.get("active_run")),
    )
    scenario_status = st.empty()
    with st.expander("Load an existing scenario"):
        try:
            saved_scenarios = scenario_store.load(path)
        except (OSError, ValueError) as error:
            st.warning(f"Could not read saved scenarios: {error}")
            saved_scenarios = {}
        if saved_scenarios:
            saved_name = st.selectbox("Saved scenarios", sorted(saved_scenarios))
            if st.button("Load saved scenario", width="stretch"):
                st.session_state.assumptions = scenario_store.apply(
                    saved_scenarios[saved_name], st.session_state.assumptions
                )
                for key in ("countries_editor", "scenario_results", "run_error"):
                    st.session_state.pop(key, None)
                clear_site_editors()
                st.session_state.scenario_save_name = saved_name
                st.session_state.view = "Baseline"
                st.rerun()
        elif not download:
            st.caption("No saved scenarios yet.")
        if download:
            scenario_upload(path)

    result = scenario_requested, scenario_status
    return result
