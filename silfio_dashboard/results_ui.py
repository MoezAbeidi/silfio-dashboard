"""Exposure summary, result comparisons, policy tables and pricing downloads."""

import polars as pl
import streamlit as st

from silfio_dashboard import map_ui
from silfio_dashboard import silfio_client as sc
from silfio_dashboard.session_memo import memo
from silfio_dashboard.ui_format import money

TABLE_ROWS_LIMIT = 5_000
NO_TABLES: dict = (
    {}
)  # one shared empty result, so the exposure before a run is reused too
exposure_values = memo(sc.exposure_values)
pricing_details = memo(sc.pricing_details)


def largest(frame: pl.DataFrame, by: str) -> pl.DataFrame:
    """At most TABLE_ROWS_LIMIT rows, the largest by `by`, with a note when rows are left out."""
    if frame.height <= TABLE_ROWS_LIMIT:
        return frame
    st.caption(
        f"Showing the {TABLE_ROWS_LIMIT:,} largest of {frame.height:,} locations by {by.replace('_', ' ')}."
    )
    result = frame.sort(by, descending=True, nulls_last=True).head(TABLE_ROWS_LIMIT)
    return result


def exposure(portfolio: pl.DataFrame) -> None:
    exposure_tables = (
        st.session_state.get(
            "scenario_results"
            if st.session_state.get("view") == "Scenario"
            else "baseline_results"
        )
        or NO_TABLES
    )
    usd_values = exposure_values(portfolio, exposure_tables)["value_usd"]
    if usd_values.null_count() == 0:
        st.metric("Insured value (USD)", money(usd_values.sum()))
    else:
        for currency, amount in (
            portfolio.group_by("currency")
            .agg(pl.col("value").sum())
            .sort("currency")
            .iter_rows()
        ):
            st.metric(f"Insured value ({currency})", f"{amount:,.0f}")


def render(
    portfolio, programme, api_url, api_key, summary_area, map_area, details_area
) -> None:
    treaties = programme[1] if programme else []
    with summary_area:
        if st.session_state.get("run_error"):
            st.error(st.session_state.run_error)
            if (
                "baseline_results" in st.session_state
                or "scenario_results" in st.session_state
            ):
                st.caption("Showing the last completed results.")

        views = {
            name: st.session_state[key]
            for name, key in (
                ("Baseline", "baseline_results"),
                ("Scenario", "scenario_results"),
            )
            if key in st.session_state
        }
        if not views:
            st.title("Portfolio")
            shown, cells = map_ui.review(portfolio, map_area)
            with details_area:
                if shown.height > map_ui.MAP_SITES_LIMIT:
                    st.caption(
                        f"{shown.height:,} sites grouped into {cells.height:,} grid cells, each drawn at its sites' "
                        "average position. Size: sites per cell. Click a cell to show its sites."
                    )
                st.dataframe(
                    sc.sort_locations(largest(shown, "value")),
                    hide_index=True,
                    width="stretch",
                )
            st.stop()

        baseline = st.session_state.get("baseline_results")
        if st.session_state.get("view") not in views:
            st.session_state.view = next(iter(views))

        left, right = st.columns([3, 1])
        view = left.radio(
            "View",
            list(views),
            horizontal=True,
            label_visibility="collapsed",
            key="view",
        )
        show_theatres = right.toggle(
            "Theatres",
            help="The theatre split of each country's activity. All three splits feed the calculation: "
            "the new-conflict split where no conflict is under way, the ongoing-conflict split where one is, "
            "and the sub-threshold split for incidents below the conflict threshold.",
        )
        tables = views[view]
        scenario_shares = (
            tables.get("scenario_theatre_shares") if view == "Scenario" else None
        )
        if view == "Scenario" and scenario_shares is None:
            st.info(
                "Missing scenario shares: update the API, then press Run scenario again."
            )
        base_kpi = sc.headline(baseline) if baseline is not None else {}
        kpi = sc.headline(tables)
        if view == "Scenario" and baseline is None:
            st.info("Run baseline in the Baseline tab to see comparison changes.")

        metrics = [
            ("Ground-up expected loss", "expected_loss"),
            ("Ground-up VaR 99%", "var_99"),
            ("Ground-up TVaR 99%", "tvar_99"),
        ]
        if kpi.get("net_expected_loss") is not None:
            metrics.append(("Insurer net expected loss", "net_expected_loss"))
        if treaties or (kpi.get("reinsurer_expected_loss") or 0) > 0:
            metrics.append(("Reinsurer expected loss", "reinsurer_expected_loss"))
        for col, (label, key) in zip(st.columns(len(metrics)), metrics):
            value, base_value = kpi.get(key), base_kpi.get(key)
            delta = None
            if view != "Baseline" and value is not None and base_value is not None:
                delta = money(value - base_value)
            col.metric(
                label,
                money(value) if value is not None else "N/A",
                delta,
                delta_color="inverse",
            )
        st.caption(
            f"{view} · annual, USD"
            + (
                " · change vs baseline"
                if view == "Scenario" and baseline is not None
                else ""
            )
        )

    sites, shown, caption, theatre_measure = map_ui.results(
        portfolio,
        tables,
        scenario_shares,
        show_theatres,
        right,
        summary_area,
        map_area,
        api_url,
        api_key,
    )
    with details_area:
        st.caption(caption)

        st.dataframe(
            sc.sort_locations(largest(shown, "expected_loss")).select(
                "region",
                "iso3",
                "property_name_or_address",
                "value_usd",
                "expected_loss",
                "bps",
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "value_usd": st.column_config.NumberColumn(
                    "Insured value (USD)", format="$%,.0f"
                ),
                "expected_loss": st.column_config.NumberColumn(
                    "Expected loss (USD)", format="$%,.0f"
                ),
                "bps": st.column_config.NumberColumn("loss cost (bps)", format="%.1f"),
                "region": "Region",
                "iso3": "Country",
                "property_name_or_address": "Property",
            },
        )

        policies = sc.policy_details(tables, programme, sites)
        if policies is not None:
            st.subheader("Policy details")
            st.dataframe(
                policies,
                hide_index=True,
                width="stretch",
                column_order=[
                    "policy_id",
                    "policy_name",
                    "n_properties",
                    "covered_value_usd",
                    "currency",
                    "deductible",
                    "limit",
                    "participation",
                    "treaties",
                    "attachment_breach_frequency",
                    "expected_ground_up_loss",
                    "expected_layer_loss",
                    "expected_insurer_gross",
                    "expected_ri_recovery",
                    "expected_reinstatement_premium",
                    "expected_insurer_net_loss",
                    "insurer_net_tvar_99",
                    "driving_country",
                    "driving_country_share",
                ],
                column_config={
                    "policy_id": "Policy",
                    "policy_name": "Name",
                    "n_properties": st.column_config.NumberColumn(
                        "Properties", format="%d"
                    ),
                    "covered_value_usd": st.column_config.NumberColumn(
                        "Insured value (USD)", format="$%,.0f"
                    ),
                    "currency": "Currency",
                    "deductible": st.column_config.NumberColumn(
                        "Deductible", format="%,.0f"
                    ),
                    "limit": st.column_config.NumberColumn("Limit", format="%,.0f"),
                    "participation": st.column_config.NumberColumn(
                        "Participation", format="percent"
                    ),
                    "treaties": "Treaties",
                    "attachment_breach_frequency": st.column_config.NumberColumn(
                        "P(attach)", format="percent"
                    ),
                    "expected_ground_up_loss": st.column_config.NumberColumn(
                        "Ground-up EL (USD)", format="$%,.0f"
                    ),
                    "expected_layer_loss": st.column_config.NumberColumn(
                        "Layer EL (USD)", format="$%,.0f"
                    ),
                    "expected_insurer_gross": st.column_config.NumberColumn(
                        "Insurer gross EL (USD)", format="$%,.0f"
                    ),
                    "expected_ri_recovery": st.column_config.NumberColumn(
                        "RI recovery (USD)", format="$%,.0f"
                    ),
                    "expected_reinstatement_premium": st.column_config.NumberColumn(
                        "Reinstatement premium (USD)", format="$%,.0f"
                    ),
                    "expected_insurer_net_loss": st.column_config.NumberColumn(
                        "Insurer net EL (USD)", format="$%,.0f"
                    ),
                    "insurer_net_tvar_99": st.column_config.NumberColumn(
                        "Net TVaR 99% (USD)", format="$%,.0f"
                    ),
                    "driving_country": "Driving country",
                    "driving_country_share": st.column_config.NumberColumn(
                        "Driving share", format="percent"
                    ),
                },
            )

        st.subheader("Pricing details")
        if "rating_factors" not in tables:
            st.info("Rating factors unavailable for this run.")

        def all_pricing_details() -> bytes:
            """Every site's pricing details, written only when the button is clicked."""
            full = sc.pricing_details(portfolio, tables).join(
                sites.select("property_name_or_address", "theatre_share"),
                on="property_name_or_address",
                how="left",
                validate="1:1",
            )
            result = (
                sc.sort_locations(full.drop("subthreshold_share", strict=False))
                .write_csv()
                .encode()
            )
            return result

        st.download_button(
            f"Download pricing details for all {sites.height:,} sites (CSV)",
            all_pricing_details,
            file_name="pricing_details.csv",
            mime="text/csv",
            on_click="ignore",
        )
        # Pick the rows to show first, so only those are matched to their theatre share.
        details = sc.sort_locations(
            largest(pricing_details(portfolio, tables), "expected_ground_up_loss").join(
                sites.select("property_name_or_address", "theatre_share"),
                on="property_name_or_address",
                how="left",
                validate="1:1",
                maintain_order="left",
            )
        )
        st.dataframe(
            details,
            hide_index=True,
            width="stretch",
            column_order=[
                "region",
                "iso3",
                "property_name_or_address",
                "building_type",
                "value_usd",
                "conflicts_simulated_ratio",
                "ongoing_conflicts",
                "mean_damage_conditional",
                "location_factor",
                "occupancy_factor",
                "hit_frequency",
                "theatre_share",
                "vulnerability_if_hit",
                "expected_ground_up_loss",
                "loss_cost_bps",
                "ground_up_tvar_99",
            ],
            column_config={
                "property_name_or_address": "Property",
                "iso3": "Country",
                "region": "Region",
                "theatre_share": st.column_config.NumberColumn(
                    "Theatre share",
                    format="percent",
                    help=f"Share of the country's {theatre_measure} in this site's theatre, using the current theatre split",
                ),
                "building_type": "Model occupancy class",
                "value_usd": st.column_config.NumberColumn(
                    "Insured value (USD)", format="$%,.0f"
                ),
                "conflicts_simulated_ratio": st.column_config.NumberColumn(
                    "P(conflict) ⓘ",
                    format="percent",
                    help=(
                        "Annual probability that a new conflict starts in the country, or that at least one "
                        "current conflict continues. Violence can still occur outside official UCDP conflicts; "
                        "that is modelled too and included in the loss cost."
                    ),
                ),
                "ongoing_conflicts": st.column_config.NumberColumn(
                    "Ongoing conflicts", format="%d"
                ),
                "mean_damage_conditional": st.column_config.NumberColumn(
                    "Country damage if conflict", format="percent"
                ),
                "location_factor": st.column_config.NumberColumn(
                    "Location relativity", format="%.3f ×"
                ),
                "occupancy_factor": st.column_config.NumberColumn(
                    "Occupancy relativity", format="%.3f ×"
                ),
                "hit_frequency": st.column_config.NumberColumn(
                    "P(damage)", format="percent"
                ),
                "vulnerability_if_hit": st.column_config.NumberColumn(
                    "Vulnerability if hit", format="percent"
                ),
                "expected_ground_up_loss": st.column_config.NumberColumn(
                    "Expected loss (USD)", format="$%,.0f"
                ),
                "loss_cost_bps": st.column_config.NumberColumn(
                    "Loss cost (bps)", format="%.2f"
                ),
                "ground_up_tvar_99": st.column_config.NumberColumn(
                    "TVaR 99% (USD)", format="$%,.0f"
                ),
            },
        )
