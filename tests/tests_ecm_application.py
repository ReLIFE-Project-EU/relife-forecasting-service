import json

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

import relife_forecasting.main as main_module
from relife_forecasting.routes import pv_hp_analysis


client = TestClient(main_module.app)


def _pick_test_archetype_with_uni() -> dict:
    archetype = next(
        (
            arch
            for arch in main_module.BUILDING_ARCHETYPES
            if isinstance(arch.get("category"), str)
            and isinstance(arch.get("country"), str)
            and isinstance(arch.get("name"), str)
            and isinstance(arch.get("uni11300"), dict)
            and isinstance(arch.get("system"), dict)
        ),
        None,
    )
    if archetype is None:
        raise AssertionError("No archetype with uni11300/system configuration available for ECM tests.")
    return archetype


def test_ecm_application_custom_bui_runs_only_requested_single_scenario(monkeypatch):
    """Exercise /ecm_application in single-scenario mode for the requested ECM set."""

    calls = []

    def _fake_iso_calc(
        bui,
        weather_source="pvgis",
        path_weather_file=None,
        sankey_graph=False,
    ):
        calls.append(
            {
                "weather_source": weather_source,
                "path_weather_file": path_weather_file,
                "sankey_graph": sankey_graph,
                "wall_u": next(
                    surface["u_value"]
                    for surface in bui["building_surface"]
                    if surface["name"] == "Opaque south surface"
                ),
                "window_u": next(
                    surface["u_value"]
                    for surface in bui["building_surface"]
                    if surface["name"] == "Transparent south surface"
                ),
                "roof_u": next(
                    surface["u_value"]
                    for surface in bui["building_surface"]
                    if surface["name"] == "Roof surface"
                ),
            }
        )
        return [{"Q_H": 1000.0, "Q_C": 100.0}], [{"Q_H_annual": 1000.0}]

    monkeypatch.setattr(main_module, "run_iso52016_simulation", _fake_iso_calc)

    bui_payload = {
        "building": {
            "name": "Custom BUI",
            "building_type_class": "Residential_single_family",
        },
        "building_surface": [
            {
                "name": "Roof surface",
                "type": "opaque",
                "area": 20.0,
                "sky_view_factor": 1.0,
                "u_value": 1.5,
                "orientation": {"tilt": 0, "azimuth": 0},
            },
            {
                "name": "Opaque south surface",
                "type": "opaque",
                "area": 12.0,
                "sky_view_factor": 0.5,
                "u_value": 1.8,
                "orientation": {"tilt": 90, "azimuth": 180},
            },
            {
                "name": "Transparent south surface",
                "type": "transparent",
                "area": 4.0,
                "sky_view_factor": 0.5,
                "u_value": 2.7,
                "g_value": 0.6,
                "height": 1.4,
                "width": 1.4,
                "orientation": {"tilt": 90, "azimuth": 180},
            },
        ],
        "building_parameters": {},
    }

    response = client.post(
        "/ecm_application",
        params={
            "archetype": "false",
            "weather_source": "pvgis",
            "u_wall": 0.25,
            "u_window": 1.1,
            "scenario_elements": "wall,window",
        },
        data={"bui_json": json.dumps(bui_payload)},
    )

    assert response.status_code == 200, response.text

    payload = response.json()

    assert payload["source"] == "custom"
    assert payload["weather_source"] == "pvgis"
    assert payload["u_values_requested"]["wall"] == 0.25
    assert payload["u_values_requested"]["window"] == 1.1
    assert payload["single_scenario_mode"]["scenario_elements"] == "wall,window"
    assert payload["single_scenario_mode"]["baseline_only"] is False
    assert payload["single_scenario_mode"]["scenario_id"] is None
    assert payload["n_scenarios"] == 1
    assert len(payload["scenarios"]) == 1

    scenario = payload["scenarios"][0]
    assert scenario["scenario_id"] == "wall+window"
    assert scenario["elements"] == ["wall", "window"]
    assert scenario["u_values"] == {
        "roof": None,
        "wall": 0.25,
        "window": 1.1,
        "slab": None,
    }
    assert "results" in scenario
    assert "annual_building" in scenario["results"]
    assert "hourly_building" in scenario["results"]
    assert "primary_energy_uni11300" in scenario["results"]
    assert "summary" in scenario["results"]["primary_energy_uni11300"]
    assert payload["uni11300_generation_mask"]["applied_mode"] == "default"

    assert len(calls) == 1
    assert calls[0]["weather_source"] == "pvgis"
    assert calls[0]["path_weather_file"] is None
    assert calls[0]["sankey_graph"] is False
    assert calls[0]["wall_u"] == 0.25
    assert calls[0]["window_u"] == 1.1
    assert calls[0]["roof_u"] == 1.5


def test_ecm_application_applies_condensing_boiler_generation_mask(monkeypatch):
    """Set eta_generation=1.1 in UNI/TS 11300 when condensing boiler mode is requested."""

    captured = {}

    def _fake_iso_calc(
        bui,
        weather_source="pvgis",
        path_weather_file=None,
        sankey_graph=False,
    ):
        _ = bui, weather_source, path_weather_file, sankey_graph
        return [{"Q_H": 1000.0, "Q_C": 0.0}], [{"Q_H_annual": 1000.0}]

    def _fake_uni11300(
        hourly_df,
        input_unit="Wh",
        heating_params_payload=None,
        cooling_params_payload=None,
    ):
        captured["input_unit"] = input_unit
        captured["heating_params_payload"] = dict(heating_params_payload or {})
        captured["cooling_params_payload"] = dict(cooling_params_payload or {})
        assert not hourly_df.empty
        return {
            "input_unit": input_unit,
            "ideal_unit": "kWh",
            "n_hours": len(hourly_df),
            "hourly_results": [{"EP_total_kWh": 1.0}],
            "summary": {"EP_total_kWh": 1.0},
        }

    monkeypatch.setattr(main_module, "run_iso52016_simulation", _fake_iso_calc)
    monkeypatch.setattr(main_module, "_compute_uni11300_full_from_hourly_df", _fake_uni11300)

    bui_payload = {
        "building": {
            "name": "Custom BUI",
            "building_type_class": "Residential_single_family",
        },
        "building_surface": [
            {
                "name": "Opaque south surface",
                "type": "opaque",
                "area": 12.0,
                "sky_view_factor": 0.5,
                "u_value": 1.8,
                "orientation": {"tilt": 90, "azimuth": 180},
            }
        ],
        "building_parameters": {},
    }

    response = client.post(
        "/ecm_application",
        params={
            "archetype": "false",
            "weather_source": "pvgis",
            "u_wall": 0.25,
            "scenario_elements": "wall",
            "uni_generation_mode": "condensing_boiler",
        },
        data={"bui_json": json.dumps(bui_payload)},
    )

    assert response.status_code == 200, response.text
    payload = response.json()

    assert captured["input_unit"].lower() == "wh"
    assert captured["heating_params_payload"]["eta_generation"] == 1.1
    assert payload["uni11300_generation_mask"]["requested_mode"] == "condensing_boiler"
    assert payload["uni11300_generation_mask"]["applied_mode"] == "condensing_boiler"
    assert payload["uni11300_generation_mask"]["metric"] == "eta_generation"
    assert payload["uni11300_generation_mask"]["mask_value"] == 1.1
    assert (
        payload["scenarios"][0]["results"]["primary_energy_uni11300"]["generation_mask"]["mask_value"]
        == 1.1
    )


@pytest.mark.parametrize("use_pv", [False, True])
def test_ecm_application_uses_hourly_heat_pump_cop(monkeypatch, use_pv):
    archetype = _pick_test_archetype_with_uni()
    timestamps = pd.date_range("2025-01-01", periods=24, freq="h")
    hourly = pd.DataFrame(
        {
            "Q_H": [3000.0] * 4 + [0.0] * 20,
            "Q_C": [0.0] * 23 + [150.0],
            "T_ext": [-5.0, 10.0, np.nan, -30.0] + [10.0] * 19 + [35.0],
        },
        index=timestamps,
    )
    monkeypatch.setattr(
        main_module, "run_iso52016_simulation", lambda *args, **kwargs: (hourly, [])
    )
    monkeypatch.setattr(
        pv_hp_analysis, "_simple_pv_hourly_profile", lambda **kwargs: np.full(24, 0.9)
    )

    params = {
        "category": archetype["category"],
        "country": archetype["country"],
        "name": archetype["name"],
        "u_wall": 0.25,
        "scenario_elements": "wall",
        "use_heat_pump": "true",
        "uni_generation_mode": "condensing_boiler",
        "hourly_columns": "Q_H",
    }
    if use_pv:
        params.update(use_pv="true", pv_kwp=1, pv_use_pvgis="false")

    response = client.post("/ecm_application", params=params)
    assert response.status_code == 200, response.text
    explicit_default = client.post("/ecm_application", params={**params, "heat_pump_cop": 3.2})
    assert explicit_default.status_code == 200, explicit_default.text
    payload = response.json()
    assert payload == explicit_default.json()

    mask = payload["uni11300_generation_mask"]
    assert mask["requested_mode"] == "condensing_boiler"
    assert mask["applied_mode"] == "heat_pump"
    assert mask["metric"] == "cop_fallback"
    assert mask["mask_value"] == 3.2
    assert mask["heat_pump_supply_temp_c"] == 45.0

    results = payload["scenarios"][0]["results"]
    uni = results["primary_energy_uni11300"]
    assert uni["heat_pump_applied"] is True
    assert "T_ext" not in results["hourly_building"][0]
    rows = uni["hourly_results"]
    assert [row["timestamp"] for row in rows] == [str(timestamp) for timestamp in timestamps]
    expected_cop = [2.335, 3.34675, 3.2, 1.818]
    assert [row["heat_pump_cop"] for row in rows[:4]] == pytest.approx(expected_cop)
    assert rows[-1]["heat_pump_cop"] == pytest.approx(5.13675)
    assert rows[-1]["E_hp_heating_kWh"] == 0.0

    expected_hp_electricity = sum(3.0 / cop for cop in expected_cop)
    assert [row["E_hp_heating_kWh"] for row in rows[:4]] == pytest.approx(
        [3.0 / cop for cop in expected_cop]
    )
    assert uni["summary"]["E_hp_heating_kWh"] == pytest.approx(expected_hp_electricity)
    assert uni["summary"]["heat_pump_cop"] == pytest.approx(12.0 / expected_hp_electricity)
    assert uni["summary"]["heat_pump_cop_fallback_hours"] == 1
    fp_electric = archetype["uni11300"]["heating_params"]["fp_electric"]
    assert uni["summary"]["EP_heat_total_kWh"] == pytest.approx(
        (expected_hp_electricity + sum(row["E_aux_total_heat_kWh"] for row in rows)) * fp_electric
    )
    assert uni["summary"]["EP_total_kWh"] == pytest.approx(
        uni["summary"]["EP_heat_total_kWh"] + rows[-1]["EP_cool_total_kWh"]
    )
    assert uni["summary"]["E_delivered_thermal_kWh"] == 0.0

    if use_pv:
        pv = results["pv_hp"]
        expected_demand = [row["E_delivered_electric_total_kWh"] for row in rows]
        assert [row["hp_electric_kWh"] for row in pv["hourly_results"]] == pytest.approx(expected_demand)
        annual_kwh = pv["summary"]["annual_kwh"]
        assert annual_kwh["self_consumption"] == pytest.approx(sum(min(load, 0.9) for load in expected_demand))
        assert annual_kwh["grid_import"] == pytest.approx(sum(max(load - 0.9, 0) for load in expected_demand))
