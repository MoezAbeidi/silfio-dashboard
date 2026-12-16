"""Exercise module boundaries without calling the pricing service."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import polars as pl
from streamlit.testing.v1 import AppTest

from silfio_dashboard import map_ui

APP = Path(__file__).resolve().parents[1] / "app.py"
LOCATION = {
    "property_name_or_address": "Test office",
    "iso3": "USA",
    "latitude": 40.7,
    "longitude": -74.0,
    "occupancy": "commercial",
    "value": 1_000_000.0,
    "currency": "USD",
}


def results(loss=1000.0):
    return {
        "portfolio_summary": pl.DataFrame(
            {
                "layer": ["ground_up"],
                "expected_loss": [loss],
                "var_99": [loss * 2],
                "tvar_99": [loss * 3],
            }
        ),
        "inventory_summary": pl.DataFrame(
            {
                "property_name_or_address": [LOCATION["property_name_or_address"]],
                "expected_ground_up_loss": [loss],
                "hit_frequency": [0.01],
                "property_value": [1_000_000.0],
            }
        ),
    }


class DashboardUITest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.app = AppTest.from_file(str(APP))
        self.app.secrets["SILFIO_API_KEY"] = ""
        self.app.secrets["SILFIO_BOOKS_DIR"] = self.folder.name
        self.app.secrets["SILFIO_SCENARIO_STORAGE"] = "download"
        self.app.session_state["session_dir"] = Path(self.folder.name)
        self.app.run()
        self.assert_clean()

    def assert_clean(self):
        self.assertFalse(self.app.exception, str(self.app.exception))

    def click(self, label):
        next(
            button for button in self.app.button if button.label == label
        ).click().run()
        self.assert_clean()

    def enter_portfolio(self):
        self.app.session_state["new_locations"] = {
            "edited_rows": {},
            "added_rows": [LOCATION],
            "deleted_rows": [],
        }
        self.click("Continue to portfolio")
        self.assertTrue(self.app.session_state["book"].startswith("My portfolio "))

    def test_landing_defers_results_imports(self):
        script = """
import sys
from streamlit.testing.v1 import AppTest
app = AppTest.from_file(sys.argv[1]).run(timeout=30)
assert not app.exception, app.exception
assert 'silfio_dashboard.results_ui' not in sys.modules
assert 'silfio_dashboard.map_ui' not in sys.modules
assert 'pyarrow.parquet' not in sys.modules
"""
        result = subprocess.run(
            [sys.executable, "-c", script, str(APP)],
            cwd=APP.parent,
            check=False,
            capture_output=True,
            text=True,
            timeout=45,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_entry_and_dialogs(self):
        self.assertIsNone(self.app.session_state["book"])
        self.click("Continue to portfolio")
        self.assertIn("at least one", self.app.error[0].value)
        self.enter_portfolio()
        self.click("Edit portfolio")
        self.click("Apply")
        saved = (
            Path(self.folder.name) / "books" / f"{self.app.session_state['book']}.csv"
        )
        self.assertEqual(pl.read_csv(saved).height, 1)
        assumptions = self.app.session_state["assumptions"]
        assumptions["countries"] = assumptions["countries"].with_columns(
            pl.lit(2.0).alias("onset_pct")
        )
        self.app.session_state["assumptions"] = assumptions
        self.click("Edit assumptions")
        self.click("Apply changes")
        self.assertEqual(
            self.app.session_state["assumptions"]["countries"]["onset_pct"][0], 2.0
        )
        self.click("Clear scenario")
        self.assertIsNone(
            self.app.session_state["assumptions"]["countries"]["onset_pct"][0]
        )
        self.app.selectbox(key="book").select(None).run()
        self.assert_clean()
        self.assertIsNone(self.app.session_state["book"])

    def test_layer_counts(self):
        self.app.secrets["SILFIO_BOOKS_DIR"] = str(APP.parent / "books")
        self.app.run()
        self.app.selectbox(key="book").select("example2").run()
        self.assertIn(
            "4 primary layers · 2 reinsurance layers",
            [c.value for c in self.app.caption],
        )

    def test_policy_entry(self):
        self.app.session_state["new_locations"] = {
            "edited_rows": {},
            "added_rows": [dict(LOCATION, policy_ids="POL-1")],
            "deleted_rows": [],
        }
        self.app.session_state["new_policies"] = {
            "edited_rows": {},
            "added_rows": [{"policy_id": "POL-1"}],
            "deleted_rows": [],
        }
        self.click("Continue to portfolio")
        self.assertIn("occurrence_limit is required", self.app.error[0].value)
        self.app.session_state["new_policies"] = {
            "edited_rows": {},
            "added_rows": [{"policy_id": "POL-1", "occurrence_limit": 500000.0}],
            "deleted_rows": [],
        }
        self.click("Continue to portfolio")
        saved = (
            Path(self.folder.name)
            / "policies"
            / f"{self.app.session_state['book']}.csv"
        )
        self.assertEqual(pl.read_csv(saved)["policy_id"][0], "POL-1")
        self.assertIn(
            "1 primary layer · 0 reinsurance layers",
            [c.value for c in self.app.caption],
        )

    def test_results_and_theatre_controls(self):
        self.enter_portfolio()
        self.app.session_state["baseline_results"] = results()
        with patch.object(map_ui, "theatres_version", side_effect=OSError("offline")):
            self.app.run()
            self.assert_clean()
            self.assertTrue(
                any(s.value == "Pricing details" for s in self.app.subheader)
            )
            self.app.toggle[0].set_value(True).run()
            self.assert_clean()
            self.assertTrue(
                any("Theatres unavailable" in w.value for w in self.app.warning)
            )

        centres = pl.DataFrame(
            {
                "iso3": ["USA"],
                "theatre_id": [1],
                "shown": [1.0],
                "latitude": [40.7],
                "longitude": [-74.0],
                "ongoing_share": [1.0],
            }
        )
        static = Path(self.folder.name) / "static"
        static.mkdir()
        (static / "fixture.json").write_text("[]")
        with (
            patch.object(map_ui, "HERE", Path(self.folder.name)),
            patch.object(map_ui, "STATIC", static),
            patch.object(map_ui, "theatres_version", return_value="fixture"),
            patch.object(map_ui, "fetch_theatres", return_value=([], centres)),
            patch.object(
                map_ui,
                "theatre_layers",
                return_value=("app/static/fixture.json", [], centres),
            ),
            patch.object(map_ui, "theatre_borders", return_value=[]),
        ):
            self.app.run()
            self.assert_clean()
            split = next(s for s in self.app.selectbox if s.label == "Theatre split")
            split.select("Sub-threshold").run()
            self.assert_clean()
            self.assertTrue(
                any(
                    "Shading: theatre share of sub-threshold incidents" in c.value
                    for c in self.app.caption
                )
            )
            self.app.session_state["scenario_results"] = results(2000.0)
            self.app.run()
            self.app.radio(key="view").set_value("Scenario").run()
            self.assert_clean()
            self.assertTrue(
                any(
                    m.delta
                    for m in self.app.metric
                    if m.label == "Ground-up expected loss"
                )
            )


if __name__ == "__main__":
    unittest.main()
