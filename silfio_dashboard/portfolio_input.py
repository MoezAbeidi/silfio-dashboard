"""Portfolio entry forms, shared fields and input validation."""

import uuid
from pathlib import Path

import polars as pl
import streamlit as st

from silfio_dashboard import silfio_client as sc

BOOK_COLUMNS = (
    "property_name_or_address",
    "iso3",
    "latitude",
    "longitude",
    "occupancy",
    "value",
    "currency",
)
# Optional: the API estimates any building size left blank from local building stock
BUILDING_COLUMNS = ("property_sqm", "building_floors", "building_height_m")

PROPERTIES_TEMPLATE = (
    ",".join((*BOOK_COLUMNS, *BUILDING_COLUMNS, "policy_ids")) + "\n"
    "Example office,ARE,25.2,55.27,commercial,100000000,USD,45000,40,,POL-001\n"
)


PROPERTY_COLUMNS = {
    "property_name_or_address": st.column_config.TextColumn(
        "Location name / address", required=True
    ),
    "iso3": st.column_config.SelectboxColumn(
        "Country",
        options=list(sc.country_names()),
        required=True,
        format_func=lambda c: f"{sc.country_names().get(c, c)} ({c})",
    ),
    "latitude": st.column_config.NumberColumn(
        "Latitude", min_value=-90.0, max_value=90.0, required=True
    ),
    "longitude": st.column_config.NumberColumn(
        "Longitude", min_value=-180.0, max_value=180.0, required=True
    ),
    "occupancy": st.column_config.SelectboxColumn(
        "Occupancy",
        options=sc.OCCUPANCIES,
        default="commercial",
        required=True,
        help="critical_industrial: refineries, power plants, oil and gas terminals, "
        "petrochemicals, desalination, key fabs or defence production. Ordinary factories are industrial.",
    ),
    "value": st.column_config.NumberColumn(
        "Insured value", min_value=0.01, required=True
    ),
    "currency": st.column_config.TextColumn(
        "Currency",
        default="USD",
        required=True,
        help="Three-letter currency code, e.g. USD, EUR or GBP.",
    ),
    **{
        name: st.column_config.NumberColumn(
            f"{label} (optional)",
            min_value=1 if name == "building_floors" else 0.01,
            step=1 if name == "building_floors" else None,
            help="Leave blank to estimate from local buildings.",
        )
        for name, label in zip(
            BUILDING_COLUMNS,
            ("Floor area (m²)", "Building floors", "Building height (m)"),
        )
    },
    "policy_ids": st.column_config.TextColumn(
        "Policy IDs (optional)",
        help="Separate multiple IDs with ;. Add matching policies in the optional Policies section below.",
    ),
}


def validate_locations(entries: pl.DataFrame, limit: int | None = None) -> pl.DataFrame:
    """Normalize and validate manually entered locations before saving them."""
    entered = entries.filter(~pl.all_horizontal(pl.all().is_null()))
    if entered.is_empty():
        raise ValueError("Add at least one location to continue.")
    entered = entered.with_columns(pl.col(pl.String).str.strip_chars()).with_columns(
        pl.col("iso3", "currency").str.to_uppercase()
    )
    required = entered.select(BOOK_COLUMNS)
    if required.select(
        pl.any_horizontal(pl.all().is_null(), pl.col(pl.String) == "").any()
    ).item():
        raise ValueError("Fill in every required field for each location.")
    if entered["property_name_or_address"].is_duplicated().any():
        raise ValueError("Give each location a unique name or address.")
    if limit is not None and entered.height > limit:
        raise ValueError(
            f"Free pricing supports up to {limit} locations. Remove extra rows or enter an API key in the sidebar."
        )
    for column, low, high in (
        ("latitude", -90, 90),
        ("longitude", -180, 180),
        ("value", 0.01, float("inf")),
    ):
        if not (
            entered[column].is_finite() & entered[column].is_between(low, high)
        ).all():
            raise ValueError(f"Enter valid {column} values for every location.")
    if not entered["iso3"].is_in(list(sc.country_names())).all():
        raise ValueError("Choose a country for every location.")
    if not entered["occupancy"].is_in(sc.OCCUPANCIES).all():
        raise ValueError("Choose a supported occupancy for every location.")
    if not entered["currency"].str.contains(r"^[A-Z]{3}$").all():
        raise ValueError("Use a three-letter currency code for every location.")
    for column in BUILDING_COLUMNS:
        if column in entered.columns:
            values = entered[column].cast(pl.Float64).drop_nulls()
            if not (values.is_finite() & (values > 0)).all():
                raise ValueError(f"Enter positive {column} values or leave them blank.")
            if column == "building_floors" and not (values == values.floor()).all():
                raise ValueError("Building floors must be whole numbers or blank.")
    return entered


def portfolio_upload() -> None:
    with st.expander("Import portfolio from CSV"):
        st.file_uploader("Properties CSV", type="csv", key="upload_properties")
        st.file_uploader("Policies CSV (optional)", type="csv", key="upload_policies")
        st.caption(
            "Map properties to policies with policy_ids; policies to treaties with reinsurance_ids."
        )
        st.caption(
            "property_sqm, building_floors and building_height_m are optional. "
            "Leave them blank and Silfio estimates the building's size from local buildings."
        )
        for label, template in (
            ("Properties", PROPERTIES_TEMPLATE),
            ("Policies", sc.POLICY_TEMPLATE),
        ):
            st.download_button(
                f"{label} template",
                template,
                f"{label.lower()}_template.csv",
                "text/csv",
                on_click="ignore",
                width="stretch",
            )
        if st.session_state.get("upload_error"):
            st.error(st.session_state.upload_error)


def policy_editor(source=None, *, key: str):
    labels = {
        name: f"{name.replace('_', ' ').capitalize()} (optional)"
        for name in sc.POLICY_COLUMNS
    }
    labels.update(
        policy_id="Policy ID (required)",
        occurrence_limit="Occurrence limit (required for insurance)",
    )
    st.caption(
        "Policy ID is required for every row; occurrence limit is required for insurance policies. "
        "All other fields are optional; blank terms use defaults and blank descriptive fields stay unset."
    )
    result = st.data_editor(
        sc.policies_frame(source).to_arrow(),
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_config={
            **labels,
            "policy_id": st.column_config.TextColumn(
                labels["policy_id"], required=True
            ),
            **{
                name: st.column_config.SelectboxColumn(labels[name], options=options)
                for name, options in {
                    "contract_type": ["insurance", "reinsurance"],
                    "deductible_type": ["excess", "franchise"],
                    "reinsurance_structure": ["quota_share", "xol"],
                    "reinsurance_basis": ["per_risk", "per_occurrence", "aggregate"],
                }.items()
            },
            "reinsurance_ids": st.column_config.TextColumn(
                labels["reinsurance_ids"], help="Separate several with ;"
            ),
        },
        key=key,
    )
    return result


def location_entry(folder: Path, free_limit: int, has_api_key: bool) -> None:
    st.title("Add your locations")
    st.markdown(
        f"Run baseline pricing for up to **{free_limit} locations for free — no API key required**."
    )
    st.caption(
        "Enter locations below, then review your portfolio and run. "
        "Addresses are labels; enter latitude and longitude for the exact location."
    )
    with st.form("new_portfolio"):
        empty = pl.DataFrame(
            schema={
                c: (
                    pl.Float64
                    if c in ("latitude", "longitude", "value", *BUILDING_COLUMNS)
                    else pl.String
                )
                for c in (*BOOK_COLUMNS, *BUILDING_COLUMNS, "policy_ids")
            }
        )
        entries = st.data_editor(
            empty.to_arrow(),
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            key="new_locations",
            column_config=PROPERTY_COLUMNS,
        )
        with st.expander("Policies (optional)"):
            st.caption(
                "Add policies here and link locations using their Policy IDs. "
                "Each policy needs an ID and occurrence limit. Leave this section empty for ground-up pricing."
            )
            policies_edit = policy_editor(key="new_policies")
        submitted = st.form_submit_button("Continue to portfolio", type="primary")
    if submitted:
        try:
            entered = validate_locations(
                pl.from_arrow(entries), None if has_api_key else free_limit
            )
            policies = pl.from_arrow(policies_edit).filter(
                ~pl.all_horizontal(pl.all().is_null())
            )
            if (
                not policies.is_empty()
                and policies["policy_id"].fill_null("").str.strip_chars().eq("").any()
            ):
                raise ValueError(
                    "Give each policy an ID so locations can reference it."
                )
            policies_csv = policies.write_csv() if not policies.is_empty() else ""
            programme = (
                sc.load_policies(policies_csv.encode()) if policies_csv else None
            )
            sc.build_payload(entered, programme=programme)
        except (ValueError, pl.exceptions.PolarsError) as error:
            st.error(str(error))
        else:
            name = f"My portfolio {uuid.uuid4().hex[:6]}"
            path = folder / f"{name}.csv"
            path.parent.mkdir(exist_ok=True)
            entered.write_csv(path)
            if policies_csv:
                policy_path = folder.parent / "policies" / path.name
                policy_path.parent.mkdir(exist_ok=True)
                policy_path.write_text(policies_csv)
            st.session_state.pop("new_policies", None)
            st.session_state.pending_book = name
            st.session_state.pop("new_locations", None)
            st.rerun()
    portfolio_upload()
    st.caption(
        "Prefer to explore first? Select an example from Portfolio in the sidebar."
    )


@st.dialog("Edit portfolio", width="large")
def edit_portfolio(
    book_path: Path, policy_path: Path | None, session_folder: Path
) -> None:
    book = st.session_state.book
    properties = sc.load_portfolio(book_path)
    if "policy_ids" not in properties.columns:
        properties = properties.with_columns(
            pl.lit(None, dtype=pl.String).alias("policy_ids")
        )
    tab_properties, tab_policies = st.tabs(["Properties", "Policies"])
    with tab_properties:
        if properties.height > 5_000:
            st.info(
                f"This book has {properties.height:,} properties, too many to edit here. "
                "Edit the CSV and import it from the sidebar."
            )
            properties_edit = properties.to_arrow()
        else:
            properties_edit = st.data_editor(
                properties.to_arrow(),
                num_rows="dynamic",
                hide_index=True,
                width="stretch",
                column_config=PROPERTY_COLUMNS,
                key=f"edit_properties_{book}",
            )
    with tab_policies:
        policies_edit = policy_editor(policy_path, key=f"edit_policies_{book}")
        st.caption("No policies: ground-up only.")
    properties_csv = (
        pl.from_arrow(properties_edit)
        .filter(~pl.all_horizontal(pl.all().is_null()))
        .write_csv()
    )
    policies_df = pl.from_arrow(policies_edit).filter(pl.col("policy_id").is_not_null())
    policies_csv = policies_df.write_csv() if not policies_df.is_empty() else ""
    down_left, down_right = st.columns(2)
    down_left.download_button(
        "Download properties",
        properties_csv,
        "properties.csv",
        "text/csv",
        on_click="ignore",
        width="stretch",
    )
    down_right.download_button(
        "Download policies",
        policies_csv or ",".join(sc.POLICY_COLUMNS),
        "policies.csv",
        "text/csv",
        on_click="ignore",
        width="stretch",
    )
    apply, cancel = st.columns(2)
    if apply.button("Apply", type="primary", width="stretch"):
        try:
            edited = pl.read_csv(properties_csv.encode())
            missing = [c for c in BOOK_COLUMNS if c not in edited.columns]
            if missing:
                raise ValueError(f"missing column(s) {', '.join(missing)}")
            if edited.is_empty():
                raise ValueError("add at least one property")
            blank = [c for c in BOOK_COLUMNS if edited[c].null_count()]
            if blank:
                raise ValueError(f"fill in {', '.join(blank)} for every property")
            if edited["property_name_or_address"].is_duplicated().any():
                raise ValueError("property names must be unique")
            check = sc.load_portfolio(
                edited.with_columns(pl.col("policy_ids").cast(pl.String))
            )
            programme = (
                sc.load_policies(policies_csv.encode()) if policies_csv else None
            )
            sc.build_payload(check, programme=programme)
        except (ValueError, pl.exceptions.PolarsError) as error:
            st.error(f"Not applied: {error}")
            return
        target = (
            book if book_path.parent == session_folder / "books" else book + " (edited)"
        )
        for folder, data in (("books", properties_csv), ("policies", policies_csv)):
            path = session_folder / folder / f"{target}.csv"
            path.parent.mkdir(exist_ok=True)
            if data:
                path.write_text(data)
            else:
                path.unlink(missing_ok=True)
        st.session_state.pop(f"edit_properties_{book}", None)
        st.session_state.pop(f"edit_policies_{book}", None)
        st.session_state.pending_book = target
        st.rerun()
    if cancel.button("Cancel", width="stretch"):
        st.session_state.pop(f"edit_properties_{book}", None)
        st.session_state.pop(f"edit_policies_{book}", None)
        st.rerun()
