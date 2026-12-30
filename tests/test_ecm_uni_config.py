import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import relife_forecasting.main as main_module
from relife_forecasting.catalogue.records import source_records
from relife_forecasting.catalogue.spec import ELECTRIC_HEATING_SYSTEMS, HeatingSystem

client = TestClient(main_module.app)


def test_custom_ecm_uses_supplied_archetype_uni_config(monkeypatch):
    archetype = next(
        entry for entry in main_module.BUILDING_ARCHETYPES if entry["name"] == "GR_SFH_2011-now"
    )

    def fake_iso_simulation(bui, **kwargs):
        _ = bui, kwargs
        hourly = pd.DataFrame({"Q_H": [1000.0], "Q_C": [1000.0]})
        return hourly, pd.DataFrame({"Q_H_annual": [1000.0]})

    monkeypatch.setattr(main_module, "run_iso52016_simulation", fake_iso_simulation)

    params = {"baseline_only": "true", "weather_source": "pvgis"}
    reference = client.post(
        "/ecm_application",
        params={
            **params,
            "archetype": "true",
            "category": archetype["category"],
            "country": archetype["country"],
            "name": archetype["name"],
        },
    )
    custom = client.post(
        "/ecm_application",
        params={**params, "archetype": "false"},
        data={
            "bui_json": json.dumps(archetype["bui"]),
            "uni11300_json": json.dumps(archetype["uni11300"]),
        },
    )
    fallback = client.post(
        "/ecm_application",
        params={**params, "archetype": "false"},
        data={"bui_json": json.dumps(archetype["bui"])},
    )

    assert reference.status_code == custom.status_code == fallback.status_code == 200
    summary = lambda response: response.json()["scenarios"][0]["results"][
        "primary_energy_uni11300"
    ]["summary"]
    assert summary(custom) == summary(reference)
    assert summary(fallback) != summary(reference)
    assert custom.json()["uni11300_config_source"] == "custom"
    assert fallback.json()["uni11300_config_source"] == "example"


def test_custom_uni_config_validation_rejects_invalid_payloads():
    archetype = next(
        entry for entry in main_module.BUILDING_ARCHETYPES if entry["name"] == "GR_SFH_2011-now"
    )
    params = {"archetype": "false", "baseline_only": "true"}
    for value in ("not-json", "[]", "{}", '{"input_unit":"kWh"}'):
        response = client.post(
            "/ecm_application",
            params=params,
            data={"bui_json": json.dumps(archetype["bui"]), "uni11300_json": value},
        )
        assert response.status_code == 400

    response = client.post(
        "/ecm_application",
        params={
            "archetype": "true",
            "category": archetype["category"],
            "country": archetype["country"],
            "name": archetype["name"],
        },
        data={"uni11300_json": json.dumps(archetype["uni11300"])},
    )
    assert response.status_code == 400


def _archetype_heated_by(heating_system):
    name = next(n for n, s in source_records().items() if s["heating_system"] == heating_system)
    return next(entry for entry in main_module.BUILDING_ARCHETYPES if entry["name"] == name)


def _baseline_energy(monkeypatch, archetype, **params):
    monkeypatch.setattr(
        main_module,
        "run_iso52016_simulation",
        lambda bui, **kwargs: (pd.DataFrame({"Q_H": [1e6], "Q_C": [1e6]}), pd.DataFrame()),
    )
    params |= {key: archetype[key] for key in ("name", "category", "country")}
    response = client.post("/ecm_application", params={"baseline_only": "true", **params})
    assert response.status_code == 200
    summary = response.json()["scenarios"][0]["results"]["primary_energy_uni11300"]["summary"]
    return {key: value for key, value in summary.items() if key.startswith(("E_delivered", "EP_"))}


@pytest.mark.parametrize("heating_system", sorted(ELECTRIC_HEATING_SYSTEMS))
def test_electric_baseline_matches_a_heat_pump_with_the_same_cop(monkeypatch, heating_system):
    archetype = _archetype_heated_by(heating_system)
    own_cop = archetype["uni11300"]["heating_params"]["eta_generation"]

    baseline = _baseline_energy(monkeypatch, archetype)
    heat_pump = _baseline_energy(
        monkeypatch, archetype, use_heat_pump="true", heat_pump_cop=own_cop
    )
    assert baseline == pytest.approx(heat_pump)


def test_condensing_boiler_replaces_an_electric_system(monkeypatch):
    archetype = _archetype_heated_by(HeatingSystem.AIR_TO_WATER_HEAT_PUMP)
    boiler = _baseline_energy(monkeypatch, archetype, uni_generation_mode="condensing_boiler")
    assert boiler["E_delivered_thermal_kWh"] > 0
