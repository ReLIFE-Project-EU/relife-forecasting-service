from __future__ import annotations

import html
import json
from collections.abc import Iterable
from contextlib import suppress
from typing import Any

import pandas as pd

try:
    from relife_forecasting.routes.uni11300_primary_energy import (
        CoolingSystemParams,
        HeatingSystemParams,
        compute_primary_energy_from_hourly_ideal,
    )
except ImportError:
    from routes.uni11300_primary_energy import (  # type: ignore
        CoolingSystemParams,
        HeatingSystemParams,
        compute_primary_energy_from_hourly_ideal,
    )

try:
    from relife_forecasting.routes.forecasting_service_functions import (
        calculate_emissions,
        calculate_savings,
    )
except ImportError:
    from routes.forecasting_service_functions import (  # type: ignore
        calculate_emissions,
        calculate_savings,
    )


def _coerce_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.index, pd.DatetimeIndex):
        return out.sort_index()

    for candidate in ("timestamp", "Unnamed: 0", "datetime", "DateTime", "date"):
        if candidate in out.columns:
            parsed = pd.to_datetime(out[candidate], errors="coerce")
            if parsed.notna().all():
                out = out.drop(columns=[candidate]).set_index(parsed)
                return out.sort_index()

    out.index = pd.date_range("2009-01-01 00:00:00", periods=len(out), freq="h")
    return out.sort_index()


def _monthly_mean(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    cols = [col for col in columns if col in df.columns]
    if not cols:
        return pd.DataFrame()
    return df[cols].resample(pd.offsets.MonthEnd()).mean()


def _monthly_sum(df: pd.DataFrame, columns: Iterable[str], scale: float = 1.0) -> pd.DataFrame:
    cols = [col for col in columns if col in df.columns]
    if not cols:
        return pd.DataFrame()
    numeric = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    monthly = numeric.resample(pd.offsets.MonthEnd()).sum()
    return monthly * scale


def _month_labels(*dfs: pd.DataFrame) -> list[str]:
    for df in dfs:
        if not df.empty:
            return [idx.strftime("%Y-%m") for idx in df.index]
    return []


def _round_frame(df: pd.DataFrame, decimals: int = 2) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        try:
            out[col] = pd.to_numeric(out[col])
        except (TypeError, ValueError):
            pass
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].round(decimals)
    return out


def _table_html(df: pd.DataFrame, *, title: str, index_label: str = "Period") -> str:
    if df.empty:
        return f"<section class='table-card'><h3>{html.escape(title)}</h3><p class='empty'>Data not available.</p></section>"

    frame = _round_frame(df)
    headers = [index_label] + list(frame.columns)
    head_html = "".join(f"<th>{html.escape(str(col))}</th>" for col in headers)
    body_rows = []
    for idx, row in frame.iterrows():
        if isinstance(idx, pd.Timestamp):
            idx_text = idx.strftime("%Y-%m")
        else:
            idx_text = str(idx)
        cells = [f"<td>{html.escape(idx_text)}</td>"]
        for value in row.tolist():
            if isinstance(value, float):
                cells.append(f"<td>{value:,.2f}</td>")
            else:
                cells.append(f"<td>{html.escape(str(value))}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    return (
        "<section class='table-card'>"
        f"<h3>{html.escape(title)}</h3>"
        "<div class='table-wrap'>"
        f"<table><thead><tr>{head_html}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"
        "</div></section>"
    )


def _safe_percent_saving(baseline: float, scenario: float) -> float | None:
    baseline = float(baseline)
    scenario = float(scenario)
    if abs(baseline) < 1e-9:
        return None
    return ((baseline - scenario) / baseline) * 100.0


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_emission_country(country: Any) -> str:
    raw = str(country or "").strip()
    if not raw:
        return "IT"

    country_key = raw.upper()
    aliases = {
        "ITALY": "IT",
        "ITALIA": "IT",
        "ITA": "IT",
        "GERMANY": "DE",
        "DEUTSCHLAND": "DE",
        "DEU": "DE",
        "GREECE": "EU",
        "GRECIA": "EU",
        "GRC": "EU",
        "GR": "EU",
        "ELLADA": "EU",
    }
    if country_key in {"IT", "EU", "DE"}:
        return country_key
    return aliases.get(country_key, "EU")


def _build_emission_component(
    *,
    label: str,
    energy_source: str,
    annual_consumption_kwh: float,
    country: str,
) -> dict[str, Any] | None:
    consumption = max(_safe_float(annual_consumption_kwh), 0.0)
    if consumption <= 1e-9:
        return None

    emissions = calculate_emissions(
        energy_source=energy_source,
        annual_consumption_kwh=consumption,
        country=country,
    )
    return {
        "label": label,
        "energy_source": energy_source,
        "annual_consumption_kwh": round(consumption, 2),
        "emission_factor_kg_per_kwh": round(_safe_float(emissions.get("emission_factor")), 4),
        "annual_emissions_kg_co2eq": round(_safe_float(emissions.get("annual_emissions_kg")), 2),
        "annual_emissions_ton_co2eq": round(_safe_float(emissions.get("annual_emissions_ton")), 3),
    }


def _build_co2_summary(
    *,
    building_country: Any,
    uni_summary: dict[str, Any],
    pv_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    country = _normalize_emission_country(building_country)
    summary = dict(uni_summary or {})

    thermal_kwh = max(_safe_float(summary.get("E_delivered_thermal_kWh")), 0.0)
    electric_total_kwh = max(
        _safe_float(summary.get("E_delivered_electric_total_kWh")),
        _safe_float(summary.get("E_delivered_electric_heat_kWh"))
        + _safe_float(summary.get("E_delivered_electric_cool_kWh")),
    )

    pv_annual = {}
    if isinstance(pv_summary, dict):
        pv_annual = dict(pv_summary.get("annual_kwh") or pv_summary)
    pv_self_consumption_kwh = max(_safe_float(pv_annual.get("self_consumption")), 0.0)
    grid_import_kwh = max(_safe_float(pv_annual.get("grid_import")), 0.0)

    if pv_self_consumption_kwh > 0.0 or grid_import_kwh > 0.0:
        residual_grid_kwh = max(
            0.0,
            electric_total_kwh - pv_self_consumption_kwh - grid_import_kwh,
        )
        grid_import_kwh += residual_grid_kwh
    else:
        grid_import_kwh = electric_total_kwh

    components: list[dict[str, Any]] = []
    for component in (
        _build_emission_component(
            label="Delivered thermal energy",
            energy_source="natural_gas",
            annual_consumption_kwh=thermal_kwh,
            country=country,
        ),
        _build_emission_component(
            label="Grid electricity",
            energy_source="grid_electricity",
            annual_consumption_kwh=grid_import_kwh,
            country=country,
        ),
        _build_emission_component(
            label="On-site PV self-consumption",
            energy_source="solar_pv",
            annual_consumption_kwh=pv_self_consumption_kwh,
            country=country,
        ),
    ):
        if component is not None:
            components.append(component)

    total_consumption_kwh = round(
        sum(_safe_float(component.get("annual_consumption_kwh")) for component in components),
        2,
    )
    total_emissions_kg = round(
        sum(_safe_float(component.get("annual_emissions_kg_co2eq")) for component in components),
        2,
    )
    total_emissions_ton = round(total_emissions_kg / 1000.0, 3)
    weighted_factor = round(
        (total_emissions_kg / total_consumption_kwh) if total_consumption_kwh > 0 else 0.0,
        4,
    )

    source_breakdown = {
        "natural_gas_kWh": round(
            sum(
                _safe_float(component.get("annual_consumption_kwh"))
                for component in components
                if component.get("energy_source") == "natural_gas"
            ),
            2,
        ),
        "grid_electricity_kWh": round(
            sum(
                _safe_float(component.get("annual_consumption_kwh"))
                for component in components
                if component.get("energy_source") == "grid_electricity"
            ),
            2,
        ),
        "solar_pv_kWh": round(
            sum(
                _safe_float(component.get("annual_consumption_kwh"))
                for component in components
                if component.get("energy_source") == "solar_pv"
            ),
            2,
        ),
    }

    return {
        "country": country,
        "method": "carrier_split_final_energy",
        "components": components,
        "totals": {
            "annual_consumption_kwh": total_consumption_kwh,
            "annual_emissions_kg_co2eq": total_emissions_kg,
            "annual_emissions_ton_co2eq": total_emissions_ton,
            "weighted_emission_factor_kg_per_kwh": weighted_factor,
            "equivalent_trees": int(total_emissions_kg / 21.0),
            "equivalent_km_car": int(total_emissions_kg / 0.120) if total_emissions_kg > 0 else 0,
            **source_breakdown,
        },
    }


def _build_ideal_load_frame(hourly_df: pd.DataFrame) -> pd.DataFrame:
    ideal = pd.DataFrame(index=hourly_df.index)

    if "Q_H" in hourly_df.columns:
        ideal["Q_ideal_heat_kWh"] = (
            pd.to_numeric(hourly_df["Q_H"], errors="coerce").fillna(0.0) * 0.001
        )
    elif "Q_HC" in hourly_df.columns:
        ideal["Q_ideal_heat_kWh"] = (
            pd.to_numeric(hourly_df["Q_HC"], errors="coerce").fillna(0.0).clip(lower=0.0) * 0.001
        )

    if "Q_C" in hourly_df.columns:
        ideal["Q_ideal_cool_kWh"] = (
            pd.to_numeric(hourly_df["Q_C"], errors="coerce").fillna(0.0) * 0.001
        )
    elif "Q_HC" in hourly_df.columns:
        ideal["Q_ideal_cool_kWh"] = (
            -pd.to_numeric(hourly_df["Q_HC"], errors="coerce").fillna(0.0)
        ).clip(lower=0.0) * 0.001

    return ideal


def _compute_uni_summary(results_df: pd.DataFrame) -> dict[str, float]:
    summary_fields = [
        "Q_ideal_heat_kWh",
        "Q_ideal_cool_kWh",
        "E_delivered_thermal_kWh",
        "E_delivered_electric_heat_kWh",
        "E_delivered_electric_cool_kWh",
        "E_delivered_electric_total_kWh",
        "EP_heat_total_kWh",
        "EP_cool_total_kWh",
        "EP_total_kWh",
    ]
    return {
        col: float(pd.to_numeric(results_df[col], errors="coerce").fillna(0.0).sum())
        for col in summary_fields
        if col in results_df.columns
    }


def _apply_heat_pump_mask(
    results_df: pd.DataFrame, generation_mask: dict[str, Any]
) -> pd.DataFrame:
    out = results_df.copy()
    try:
        heat_pump_cop = float(
            generation_mask.get("heat_pump_cop") or generation_mask.get("mask_value") or 3.2
        )
    except (TypeError, ValueError, OverflowError):
        heat_pump_cop = 3.2
    try:
        fp_electric = float(generation_mask.get("fp_electric") or 2.18)
    except (TypeError, ValueError, OverflowError):
        fp_electric = 2.18

    q_ideal_heat = (
        pd.to_numeric(out.get("Q_ideal_heat_kWh", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    e_aux_heat = (
        pd.to_numeric(
            out.get("E_aux_total_heat_kWh", out.get("E_delivered_electric_heat_kWh", 0.0)),
            errors="coerce",
        )
        .fillna(0.0)
        .clip(lower=0.0)
    )
    e_electric_cool = (
        pd.to_numeric(out.get("E_delivered_electric_cool_kWh", 0.0), errors="coerce")
        .fillna(0.0)
        .clip(lower=0.0)
    )
    ep_cool = pd.to_numeric(out.get("EP_cool_total_kWh", 0.0), errors="coerce").fillna(0.0)

    e_hp_heating = (q_ideal_heat / heat_pump_cop).clip(lower=0.0)
    e_electric_heat_total = e_hp_heating + e_aux_heat

    out["E_hp_heating_kWh"] = e_hp_heating
    out["E_delivered_electric_heat_kWh"] = e_electric_heat_total
    out["E_delivered_electric_total_kWh"] = e_electric_heat_total + e_electric_cool
    # Replace gas-based heating with electric heat pump consumption.
    if "E_delivered_thermal_kWh" in out.columns:
        out["E_delivered_thermal_kWh"] = 0.0
    if "EP_thermal_kWh" in out.columns:
        out["EP_thermal_kWh"] = 0.0
    out["EP_heat_total_kWh"] = out["E_delivered_electric_heat_kWh"] * fp_electric
    if "EP_electric_heat_kWh" in out.columns:
        out["EP_electric_heat_kWh"] = out["EP_heat_total_kWh"]
    out["EP_total_kWh"] = out["EP_heat_total_kWh"] + ep_cool
    return out


def _compute_uni_from_building_hourly(
    hourly_df: pd.DataFrame,
    generation_mask: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    if hourly_df.empty:
        return pd.DataFrame(), {}

    generation_mask = generation_mask or {}
    ideal = _build_ideal_load_frame(hourly_df)
    if ideal.empty:
        return pd.DataFrame(), {}

    heating_kwargs: dict[str, Any] = {}
    if generation_mask.get("applied_mode") != "heat_pump":
        eta_generation = generation_mask.get("heating_eta_generation")
        if eta_generation is None and generation_mask.get("metric") == "eta_generation":
            eta_generation = generation_mask.get("mask_value")
        if eta_generation is not None:
            with suppress(TypeError, ValueError, OverflowError):
                heating_kwargs["eta_generation"] = float(eta_generation)
        heating_kwargs["electric_generator"] = bool(generation_mask.get("electric_generator"))

    results_df = compute_primary_energy_from_hourly_ideal(
        df_hourly=ideal,
        heat_col="Q_ideal_heat_kWh",
        cool_col="Q_ideal_cool_kWh",
        heating_params=HeatingSystemParams(**heating_kwargs),
        cooling_params=CoolingSystemParams(),
    )

    if generation_mask.get("applied_mode") == "heat_pump":
        results_df = _apply_heat_pump_mask(results_df, generation_mask)

    return results_df, _compute_uni_summary(results_df)


def _annual_summary_frame(
    baseline_iso_annual: dict[str, float],
    scenario_iso_annual: dict[str, float],
    baseline_uni_summary: dict[str, Any],
    scenario_uni_summary: dict[str, Any],
) -> pd.DataFrame:
    rows = [
        {
            "metric": "Heating need ISO 52016",
            "unit": "kWh",
            "baseline": float(baseline_iso_annual.get("Q_H_kWh", 0.0)),
            "scenario": float(scenario_iso_annual.get("Q_H_kWh", 0.0)),
        },
        {
            "metric": "Cooling need ISO 52016",
            "unit": "kWh",
            "baseline": float(baseline_iso_annual.get("Q_C_kWh", 0.0)),
            "scenario": float(scenario_iso_annual.get("Q_C_kWh", 0.0)),
        },
        {
            "metric": "Primary energy heating UNI/TS 11300",
            "unit": "kWh",
            "baseline": float(baseline_uni_summary.get("EP_heat_total_kWh", 0.0)),
            "scenario": float(scenario_uni_summary.get("EP_heat_total_kWh", 0.0)),
        },
        {
            "metric": "Primary energy total UNI/TS 11300",
            "unit": "kWh",
            "baseline": float(baseline_uni_summary.get("EP_total_kWh", 0.0)),
            "scenario": float(scenario_uni_summary.get("EP_total_kWh", 0.0)),
        },
    ]

    for row in rows:
        row["saving_pct"] = _safe_percent_saving(row["baseline"], row["scenario"])

    return pd.DataFrame(rows)


def _join_frames(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    combined = pd.DataFrame()
    for frame in frames:
        if frame.empty:
            continue
        combined = frame.copy() if combined.empty else combined.join(frame, how="outer")
    return combined


def _build_mask_text(generation_mask: dict[str, Any]) -> str:
    applied_mode = generation_mask.get("applied_mode") or "default"
    metric = generation_mask.get("metric")
    mask_value = generation_mask.get("mask_value")
    if metric in {None, ""} and mask_value in {None, ""}:
        return str(applied_mode)
    value_text = "-" if mask_value in {None, ""} else str(mask_value)
    return f"{applied_mode} ({metric or '-'}: {value_text})"


def _humanize_token(value: Any) -> str:
    return str(value).replace("_", " ").strip()


def _format_metric_value(value: Any) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return str(value)


def _format_saving_text(value: float | None) -> str:
    if value is None:
        return "n.a."
    return f"{float(value):.1f}%"


def _scenario_option_tokens(meta: dict[str, Any], generation_mask: dict[str, Any]) -> list[str]:
    tokens: list[str] = []
    raw_tokens = meta.get("combo") or meta.get("elements") or []
    for token in raw_tokens:
        token_text = str(token).strip()
        if token_text and token_text not in tokens:
            tokens.append(token_text)

    applied_mode = str(generation_mask.get("applied_mode") or "").strip()
    requested_mode = str(generation_mask.get("requested_mode") or "").strip()
    if applied_mode == "heat_pump" and "heat_pump" not in tokens:
        tokens.append("heat_pump")
    elif requested_mode not in {"", "default"} and requested_mode not in tokens:
        tokens.append(requested_mode)

    if meta.get("pv_config") and "pv" not in tokens:
        tokens.append("pv")

    return tokens


def _build_scenario_options_text(meta: dict[str, Any], generation_mask: dict[str, Any]) -> str:
    tokens = _scenario_option_tokens(meta, generation_mask)
    if not tokens:
        return "generation only"
    return ", ".join(_humanize_token(token) for token in tokens)


def _build_generation_setup_text(meta: dict[str, Any], generation_mask: dict[str, Any]) -> str:
    parts: list[str] = []
    applied_mode = str(generation_mask.get("applied_mode") or "").strip()
    requested_mode = str(generation_mask.get("requested_mode") or "").strip()
    mode = applied_mode if applied_mode not in {"", "default"} else requested_mode
    if mode not in {"", "default"}:
        parts.append(_humanize_token(mode))
    else:
        parts.append("default")

    pv_config = meta.get("pv_config") or {}
    pv_kwp = pv_config.get("pv_kwp")
    if pv_kwp not in {None, ""}:
        parts.append(f"PV {_format_metric_value(pv_kwp)} kWp")
    elif pv_config:
        parts.append("PV")

    return " + ".join(parts)


def _build_eta_values_text(generation_mask: dict[str, Any]) -> str:
    values: list[str] = []
    heating_eta = generation_mask.get("heating_eta_generation")
    if heating_eta is None and generation_mask.get("metric") == "eta_generation":
        heating_eta = generation_mask.get("mask_value")
    if heating_eta not in {None, ""}:
        values.append(f"eta_generation={_format_metric_value(heating_eta)}")

    heat_pump_cop = generation_mask.get("heat_pump_cop")
    if (
        heat_pump_cop is None
        and str(generation_mask.get("applied_mode") or "").strip() == "heat_pump"
    ):
        heat_pump_cop = generation_mask.get("mask_value")
    if heat_pump_cop not in {None, ""}:
        values.append(f"COP={_format_metric_value(heat_pump_cop)}")

    return ", ".join(values) if values else "-"


def _build_scenario_summary_table_html(
    *,
    baseline_entry: dict[str, Any],
    scenario_entries: list[dict[str, Any]],
) -> str:
    headers = [
        "Scenario",
        "Description",
        "ECM options",
        "Generation setup",
        "Eta / COP",
        "ISO 52016 saving [%]",
        "Primary energy saving [%]",
        "Annual CO2 [t/y]",
        "CO2 saving [%]",
    ]

    baseline_iso_total = float(baseline_entry["iso_annual"].get("Q_H_kWh", 0.0)) + float(
        baseline_entry["iso_annual"].get("Q_C_kWh", 0.0)
    )
    baseline_primary_total = float(baseline_entry["uni_summary"].get("EP_total_kWh", 0.0))

    header_html = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
    body_rows: list[str] = []
    for entry in scenario_entries:
        scenario_iso_total = float(entry["iso_annual"].get("Q_H_kWh", 0.0)) + float(
            entry["iso_annual"].get("Q_C_kWh", 0.0)
        )
        scenario_primary_total = float(entry["uni_summary"].get("EP_total_kWh", 0.0))
        iso_saving = _safe_percent_saving(baseline_iso_total, scenario_iso_total)
        primary_saving = _safe_percent_saving(baseline_primary_total, scenario_primary_total)
        meta = entry["meta"]
        generation_mask = entry["generation_mask"]
        co2_totals = entry["co2"].get("totals") or {}
        co2_baseline = baseline_entry["co2"].get("totals") or {}
        co2_saving = _safe_percent_saving(
            _safe_float(co2_baseline.get("annual_emissions_kg_co2eq")),
            _safe_float(co2_totals.get("annual_emissions_kg_co2eq")),
        )

        values = [
            entry["label"],
            str(meta.get("description") or entry["label"] or "-"),
            _build_scenario_options_text(meta, generation_mask),
            _build_generation_setup_text(meta, generation_mask),
            _build_eta_values_text(generation_mask),
            _format_saving_text(iso_saving),
            _format_saving_text(primary_saving),
            _format_metric_value(co2_totals.get("annual_emissions_ton_co2eq")),
            _format_saving_text(co2_saving),
        ]
        row_html = "".join(f"<td>{html.escape(str(value))}</td>" for value in values)
        body_rows.append(f"<tr>{row_html}</tr>")

    return (
        "<section class='table-card summary-table-card'>"
        "<h3>Scenario summary</h3>"
        "<p class='chart-note'>Each row is compared against the baseline. ISO 52016 saving uses annual heating and cooling needs; primary energy saving uses annual UNI/TS 11300 total primary energy.</p>"
        "<div class='table-wrap'>"
        f"<table><thead><tr>{header_html}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"
        "</div></section>"
    )


def _prepare_report_entry(
    *,
    label: str,
    scenario_meta: dict[str, Any],
    hourly_df: pd.DataFrame,
    uni_results: dict[str, Any],
    building_country: Any,
    pv_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    hourly_df = _coerce_datetime_index(hourly_df)
    generation_mask = (
        (uni_results.get("generation_mask") if isinstance(uni_results, dict) else None)
        or scenario_meta.get("generation_mask")
        or {}
    )

    uni_hourly, uni_summary = _compute_uni_from_building_hourly(
        hourly_df,
        generation_mask=generation_mask,
    )
    if uni_hourly.empty:
        uni_hourly = _coerce_datetime_index(
            pd.DataFrame((uni_results or {}).get("hourly_results") or [])
        )
        uni_summary = (uni_results or {}).get("summary") or {}

    iso_annual = {
        "Q_H_kWh": float(
            pd.to_numeric(hourly_df.get("Q_H", pd.Series(dtype=float)), errors="coerce")
            .fillna(0.0)
            .sum()
            * 0.001
        ),
        "Q_C_kWh": float(
            pd.to_numeric(hourly_df.get("Q_C", pd.Series(dtype=float)), errors="coerce")
            .fillna(0.0)
            .sum()
            * 0.001
        ),
    }
    # Always compute CO2 from the UNI summary used in the report.
    # This avoids mixing server-side summaries with locally recomputed UNI numbers,
    # which can lead to inconsistent baselines vs scenarios.
    co2 = _build_co2_summary(
        building_country=building_country,
        uni_summary=uni_summary,
        pv_summary=pv_summary,
    )

    return {
        "label": label,
        "meta": dict(scenario_meta),
        "generation_mask": generation_mask,
        "hourly": hourly_df,
        "uni_hourly": uni_hourly,
        "uni_summary": uni_summary,
        "iso_annual": iso_annual,
        "co2": co2,
    }


def _annual_summary_multi_frame(
    *,
    baseline_entry: dict[str, Any],
    scenario_entries: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    metric_specs = [
        (
            "Heating need ISO 52016",
            "kWh",
            lambda entry: float(entry["iso_annual"].get("Q_H_kWh", 0.0)),
        ),
        (
            "Cooling need ISO 52016",
            "kWh",
            lambda entry: float(entry["iso_annual"].get("Q_C_kWh", 0.0)),
        ),
        (
            "Primary energy heating UNI/TS 11300",
            "kWh",
            lambda entry: float(entry["uni_summary"].get("EP_heat_total_kWh", 0.0)),
        ),
        (
            "Primary energy total UNI/TS 11300",
            "kWh",
            lambda entry: float(entry["uni_summary"].get("EP_total_kWh", 0.0)),
        ),
    ]

    rows: list[dict[str, Any]] = []
    chart_payload = {
        "labels": [],
        "baseline": [],
        "scenarios": [
            {"label": entry["label"], "values": [], "savings_pct": []} for entry in scenario_entries
        ],
    }

    for metric, unit, getter in metric_specs:
        baseline_value = getter(baseline_entry)
        row: dict[str, Any] = {"metric": metric, "unit": unit, "Baseline": baseline_value}
        chart_payload["labels"].append(metric)
        chart_payload["baseline"].append(round(baseline_value, 2))

        for idx, entry in enumerate(scenario_entries):
            scenario_value = getter(entry)
            saving = _safe_percent_saving(baseline_value, scenario_value)
            row[entry["label"]] = scenario_value
            row[f"{entry['label']} saving [%]"] = saving
            chart_payload["scenarios"][idx]["values"].append(round(scenario_value, 2))
            chart_payload["scenarios"][idx]["savings_pct"].append(
                None if saving is None else round(float(saving), 2)
            )

        rows.append(row)

    return pd.DataFrame(rows), chart_payload


def _co2_summary_multi_frame(
    *,
    baseline_entry: dict[str, Any],
    scenario_entries: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    baseline_totals = baseline_entry["co2"].get("totals") or {}
    baseline_emissions_kg = _safe_float(baseline_totals.get("annual_emissions_kg_co2eq"))

    rows: list[dict[str, Any]] = [
        {
            "scenario": baseline_entry["label"],
            "final_energy_kWh": _safe_float(baseline_totals.get("annual_consumption_kwh")),
            "annual_emissions_kg_co2eq": baseline_emissions_kg,
            "annual_emissions_ton_co2eq": _safe_float(
                baseline_totals.get("annual_emissions_ton_co2eq")
            ),
            "weighted_factor_kg_per_kWh": _safe_float(
                baseline_totals.get("weighted_emission_factor_kg_per_kwh")
            ),
            "natural_gas_kWh": _safe_float(baseline_totals.get("natural_gas_kWh")),
            "grid_electricity_kWh": _safe_float(baseline_totals.get("grid_electricity_kWh")),
            "solar_pv_kWh": _safe_float(baseline_totals.get("solar_pv_kWh")),
            "saving_vs_baseline_kg_co2eq": 0.0,
            "saving_vs_baseline_pct": 0.0,
        }
    ]
    chart_payload = {
        "labels": [baseline_entry["label"]],
        "emissions_ton": [_safe_float(baseline_totals.get("annual_emissions_ton_co2eq"))],
        "savings_pct": [0.0],
    }

    for entry in scenario_entries:
        totals = entry["co2"].get("totals") or {}
        emissions_kg = _safe_float(totals.get("annual_emissions_kg_co2eq"))
        savings = calculate_savings(baseline_emissions_kg, emissions_kg)
        rows.append(
            {
                "scenario": entry["label"],
                "final_energy_kWh": _safe_float(totals.get("annual_consumption_kwh")),
                "annual_emissions_kg_co2eq": emissions_kg,
                "annual_emissions_ton_co2eq": _safe_float(totals.get("annual_emissions_ton_co2eq")),
                "weighted_factor_kg_per_kWh": _safe_float(
                    totals.get("weighted_emission_factor_kg_per_kwh")
                ),
                "natural_gas_kWh": _safe_float(totals.get("natural_gas_kWh")),
                "grid_electricity_kWh": _safe_float(totals.get("grid_electricity_kWh")),
                "solar_pv_kWh": _safe_float(totals.get("solar_pv_kWh")),
                "saving_vs_baseline_kg_co2eq": _safe_float(savings.get("absolute_kg_co2eq")),
                "saving_vs_baseline_pct": _safe_float(savings.get("percentage")),
            }
        )
        chart_payload["labels"].append(entry["label"])
        chart_payload["emissions_ton"].append(_safe_float(totals.get("annual_emissions_ton_co2eq")))
        chart_payload["savings_pct"].append(_safe_float(savings.get("percentage")))

    return pd.DataFrame(rows), chart_payload


def build_ecm_multi_scenario_report_html(
    *,
    report_title: str,
    building_meta: dict[str, Any],
    baseline_hourly: pd.DataFrame,
    baseline_uni_results: dict[str, Any],
    scenario_contexts: list[dict[str, Any]],
) -> str:
    baseline_entry = _prepare_report_entry(
        label="Baseline",
        scenario_meta={
            "label": "Baseline",
            "elements": [],
            "generation_mask": baseline_uni_results.get("generation_mask") or {},
        },
        hourly_df=baseline_hourly,
        uni_results=baseline_uni_results,
        building_country=building_meta.get("country"),
    )

    prepared_scenarios: list[dict[str, Any]] = []
    for idx, context in enumerate(scenario_contexts, start=1):
        scenario_meta = dict(context.get("scenario_meta") or {})
        scenario_label = (
            str(scenario_meta.get("label") or f"Scenario {idx}").strip() or f"Scenario {idx}"
        )
        hourly_payload = context.get("hourly_building")
        prepared_scenarios.append(
            _prepare_report_entry(
                label=scenario_label,
                scenario_meta=scenario_meta,
                hourly_df=hourly_payload
                if isinstance(hourly_payload, pd.DataFrame)
                else pd.DataFrame(hourly_payload or []),
                uni_results=context.get("primary_energy_uni11300") or {},
                building_country=building_meta.get("country"),
                pv_summary=context.get("pv_hp_summary"),
            )
        )

    if not prepared_scenarios:
        raise ValueError("At least one ECM scenario is required to build the report.")

    baseline_temp_monthly = _monthly_mean(baseline_entry["hourly"], ["T_ext", "T_op"]).rename(
        columns={"T_ext": "Baseline T_ext [°C]", "T_op": "Baseline T_op [°C]"}
    )
    temp_monthly = _join_frames(
        [
            baseline_temp_monthly,
            *[
                _monthly_mean(entry["hourly"], ["T_op"]).rename(
                    columns={"T_op": f"{entry['label']} T_op [°C]"}
                )
                for entry in prepared_scenarios
            ],
        ]
    )

    baseline_iso_monthly = _monthly_sum(
        baseline_entry["hourly"], ["Q_H", "Q_C"], scale=0.001
    ).rename(columns={"Q_H": "Baseline Q_H [kWh]", "Q_C": "Baseline Q_C [kWh]"})
    iso_monthly = _join_frames(
        [
            baseline_iso_monthly,
            *[
                _monthly_sum(entry["hourly"], ["Q_H", "Q_C"], scale=0.001).rename(
                    columns={
                        "Q_H": f"{entry['label']} Q_H [kWh]",
                        "Q_C": f"{entry['label']} Q_C [kWh]",
                    }
                )
                for entry in prepared_scenarios
            ],
        ]
    )

    baseline_uni_monthly = _monthly_sum(
        baseline_entry["uni_hourly"],
        ["EP_heat_total_kWh", "EP_cool_total_kWh", "EP_total_kWh"],
    ).rename(
        columns={
            "EP_heat_total_kWh": "Baseline EP_heat [kWh]",
            "EP_cool_total_kWh": "Baseline EP_cool [kWh]",
            "EP_total_kWh": "Baseline EP_total [kWh]",
        }
    )
    uni_monthly = _join_frames(
        [
            baseline_uni_monthly,
            *[
                _monthly_sum(
                    entry["uni_hourly"],
                    ["EP_heat_total_kWh", "EP_cool_total_kWh", "EP_total_kWh"],
                ).rename(
                    columns={
                        "EP_heat_total_kWh": f"{entry['label']} EP_heat [kWh]",
                        "EP_cool_total_kWh": f"{entry['label']} EP_cool [kWh]",
                        "EP_total_kWh": f"{entry['label']} EP_total [kWh]",
                    }
                )
                for entry in prepared_scenarios
            ],
        ]
    )

    annual_summary, annual_chart_payload = _annual_summary_multi_frame(
        baseline_entry=baseline_entry,
        scenario_entries=prepared_scenarios,
    )
    co2_summary, co2_chart_payload = _co2_summary_multi_frame(
        baseline_entry=baseline_entry,
        scenario_entries=prepared_scenarios,
    )

    months = _month_labels(temp_monthly, iso_monthly, uni_monthly)
    chart_payload = {
        "hourly_labels": [idx.strftime("%Y-%m-%d %H:%M") for idx in baseline_entry["hourly"].index],
        "temperature": {
            "baseline_t_ext": pd.to_numeric(
                baseline_entry["hourly"].get(
                    "T_ext", pd.Series(index=baseline_entry["hourly"].index, dtype=float)
                ),
                errors="coerce",
            )
            .ffill()
            .fillna(0.0)
            .round(3)
            .tolist(),
            "baseline_t_op": pd.to_numeric(
                baseline_entry["hourly"].get(
                    "T_op", pd.Series(index=baseline_entry["hourly"].index, dtype=float)
                ),
                errors="coerce",
            )
            .ffill()
            .fillna(0.0)
            .round(3)
            .tolist(),
            "scenarios": [
                {
                    "label": entry["label"],
                    "t_op": pd.to_numeric(
                        entry["hourly"].get(
                            "T_op", pd.Series(index=entry["hourly"].index, dtype=float)
                        ),
                        errors="coerce",
                    )
                    .ffill()
                    .fillna(0.0)
                    .round(3)
                    .tolist(),
                }
                for entry in prepared_scenarios
            ],
        },
        "months": months,
        "iso_monthly": {
            "baseline_qh": iso_monthly.get("Baseline Q_H [kWh]", pd.Series(dtype=float))
            .fillna(0.0)
            .round(2)
            .tolist(),
            "baseline_qc": iso_monthly.get("Baseline Q_C [kWh]", pd.Series(dtype=float))
            .fillna(0.0)
            .round(2)
            .tolist(),
            "scenarios": [
                {
                    "label": entry["label"],
                    "qh": iso_monthly.get(f"{entry['label']} Q_H [kWh]", pd.Series(dtype=float))
                    .fillna(0.0)
                    .round(2)
                    .tolist(),
                    "qc": iso_monthly.get(f"{entry['label']} Q_C [kWh]", pd.Series(dtype=float))
                    .fillna(0.0)
                    .round(2)
                    .tolist(),
                }
                for entry in prepared_scenarios
            ],
        },
        "uni_monthly": {
            "baseline_ep_total": uni_monthly.get("Baseline EP_total [kWh]", pd.Series(dtype=float))
            .fillna(0.0)
            .round(2)
            .tolist(),
            "baseline_ep_heat": uni_monthly.get("Baseline EP_heat [kWh]", pd.Series(dtype=float))
            .fillna(0.0)
            .round(2)
            .tolist(),
            "scenarios": [
                {
                    "label": entry["label"],
                    "ep_total": uni_monthly.get(
                        f"{entry['label']} EP_total [kWh]", pd.Series(dtype=float)
                    )
                    .fillna(0.0)
                    .round(2)
                    .tolist(),
                    "ep_heat": uni_monthly.get(
                        f"{entry['label']} EP_heat [kWh]", pd.Series(dtype=float)
                    )
                    .fillna(0.0)
                    .round(2)
                    .tolist(),
                }
                for entry in prepared_scenarios
            ],
        },
        "annual": annual_chart_payload,
        "co2": co2_chart_payload,
    }

    monthly_tables_html = "".join(
        [
            _table_html(temp_monthly, title="Monthly average temperatures", index_label="Month"),
            _table_html(iso_monthly, title="Monthly ISO 52016 energy needs", index_label="Month"),
            _table_html(
                uni_monthly, title="Monthly UNI/TS 11300 primary energy", index_label="Month"
            ),
        ]
    )
    annual_table_html = _table_html(
        annual_summary.set_index("metric"),
        title="Annual baseline vs selected scenarios summary"
        if len(prepared_scenarios) > 1
        else "Annual baseline vs ECM summary",
        index_label="Indicator",
    )
    co2_table_html = _table_html(
        co2_summary.set_index("scenario"),
        title="Annual CO2 emissions and carrier split",
        index_label="Scenario",
    )

    building_title = " / ".join(
        [
            str(building_meta.get("name") or "building"),
            str(building_meta.get("country") or "country"),
            str(building_meta.get("category") or "category"),
        ]
    )
    scenario_labels = [entry["label"] for entry in prepared_scenarios]
    scenario_list_text = ", ".join(scenario_labels)
    scenario_summary_table_html = _build_scenario_summary_table_html(
        baseline_entry=baseline_entry,
        scenario_entries=prepared_scenarios,
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(report_title)}</title>
  <script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"></script>
  <style>
    :root {{
      --bg: #007F5F;
      --p1: #007F5F;
      --p2: #2B9348;
      --p3: #55A630;
      --p4: #80B918;
      --p5: #AACC00;
      --p6: #BFD200;
      --p7: #D4D700;
      --p8: #DDDF00;
      --p9: #EEEF20;
      --p10: #FFFF3F;
      --panel: #ffffff;
      --panel-strong: rgba(255, 255, 255, 0.92);
      --ink: #007F5F;
      --muted: #2B9348;
      --accent: #ffffff;
      --accent-2: #ffffff;
      --accent-3: #ffffff;
      --line: rgba(0, 127, 95, 0.16);
      --shadow: 0 18px 40px rgba(0, 127, 95, 0.16);
      --font-brand: "Indivisible", Arial, sans-serif;
    }}
    @font-face {{
      font-family: "Indivisible";
      src: local("Indivisible"), local("Indivisible Regular");
      font-style: normal;
      font-weight: 400;
      font-display: swap;
    }}
    @font-face {{
      font-family: "Indivisible";
      src: local("Indivisible Bold"), local("Indivisible");
      font-style: normal;
      font-weight: 700;
      font-display: swap;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: var(--font-brand);
      background: var(--p1);
      background: linear-gradient(
        180deg,
        var(--p1) 0%,
        var(--p2) 12%,
        var(--p3) 24%,
        var(--p4) 36%,
        var(--p5) 52%,
        var(--p6) 64%,
        var(--p7) 76%,
        var(--p8) 86%,
        var(--p9) 94%,
        var(--p10) 100%
      );
      color: var(--ink);
    }}
    .page {{
      max-width: 1440px;
      margin: 0 auto;
      padding: 28px;
    }}
    .hero {{
      background: rgba(255, 255, 255, 0.9);
      border: 1px solid rgba(255, 255, 255, 0.55);
      border-radius: 28px;
      padding: 28px;
      box-shadow: var(--shadow);
      backdrop-filter: blur(4px);
    }}
    .eyebrow {{
      margin: 0 0 8px;
      text-transform: uppercase;
      letter-spacing: 0.14em;
      font-size: 12px;
      color: var(--p1);
      font-weight: 700;
    }}
    h1 {{
      margin: 0;
      font-size: clamp(30px, 4vw, 54px);
      line-height: 1.02;
      font-family: var(--font-brand);
      font-weight: 700;
    }}
    .subtitle {{
      margin: 14px 0 0;
      max-width: 920px;
      font-size: 18px;
      line-height: 1.6;
      color: var(--muted);
    }}
    .meta-grid {{
      display: grid;
      gap: 16px;
      margin-top: 24px;
    }}
    .meta-grid {{
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    }}
    .meta-card, .chart-card, .table-card {{
      background: var(--panel);
      border: 1px solid rgba(255, 255, 255, 0.6);
      border-radius: 22px;
      box-shadow: var(--shadow);
    }}
    .meta-card {{
      padding: 18px 20px;
    }}
    .meta-label {{
      display: block;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.12em;
      color: var(--muted);
      margin-bottom: 8px;
    }}
    .meta-value {{
      font-size: 20px;
      line-height: 1.35;
      color: var(--ink);
      font-family: var(--font-brand);
    }}
    .section-title {{
      margin: 34px 0 18px;
      font-size: 28px;
      font-family: var(--font-brand);
      font-weight: 700;
    }}
    .chart-grid {{
      display: grid;
      gap: 18px;
      grid-template-columns: 1fr;
    }}
    .chart-card {{
      padding: 20px 20px 12px;
    }}
    .chart-card h3, .table-card h3 {{
      margin: 0 0 12px;
      font-size: 20px;
      font-family: var(--font-brand);
      font-weight: 700;
    }}
    .chart-note {{
      margin: 0 0 14px;
      color: var(--muted);
      font-size: 14px;
      line-height: 1.5;
    }}
    .chart {{
      width: 100%;
      min-height: 420px;
    }}
    .table-grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 18px;
      margin-top: 18px;
    }}
    .table-card {{
      padding: 18px;
    }}
    .summary-table-card {{
      margin-top: 24px;
    }}
    .table-wrap {{
      overflow-x: auto;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      min-width: 760px;
    }}
    thead {{
      background: rgba(170, 204, 0, 0.18);
    }}
    th, td {{
      padding: 10px 12px;
      border-bottom: 1px solid var(--line);
      text-align: left;
      font-size: 14px;
    }}
    th {{
      font-family: var(--font-brand);
      font-weight: 700;
    }}
    tbody tr:nth-child(even) {{
      background: rgba(212, 215, 0, 0.1);
    }}
    .empty {{
      color: var(--muted);
      margin: 0;
    }}
    @media (max-width: 720px) {{
      .page {{ padding: 16px; }}
      .hero {{ padding: 22px; border-radius: 20px; }}
      .chart {{ min-height: 320px; }}
      table {{ min-width: 640px; }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <section class="hero">
      <p class="eyebrow">ECM Comparison Report</p>
      <h1>{html.escape(report_title)}</h1>
      <p class="subtitle">
        Comparison between the baseline and the selected renovation scenarios for <strong>{html.escape(building_title)}</strong>.
        Included scenarios: <strong>{html.escape(scenario_list_text)}</strong>. The summary table below lists the scenario description,
        selected ECM options, generation setup and annual savings against the baseline.
      </p>
      <div class="meta-grid">
        <article class="meta-card"><span class="meta-label">Building</span><strong class="meta-value">{html.escape(str(building_meta.get("name") or "-"))}</strong></article>
        <article class="meta-card"><span class="meta-label">Category</span><strong class="meta-value">{html.escape(str(building_meta.get("category") or "-"))}</strong></article>
        <article class="meta-card"><span class="meta-label">Country</span><strong class="meta-value">{html.escape(str(building_meta.get("country") or "-"))}</strong></article>
        <article class="meta-card"><span class="meta-label">Weather Source</span><strong class="meta-value">{html.escape(str(building_meta.get("weather_source") or "-"))}</strong></article>
      </div>
      {scenario_summary_table_html}
    </section>

    <h2 class="section-title">Charts</h2>
    <section class="chart-grid">
      <article class="chart-card">
        <h3>Hourly temperature trends</h3>
        <p class="chart-note">Baseline operative temperature and all selected scenario operative temperatures with the outdoor reference temperature.</p>
        <div id="temperatureChart" class="chart"></div>
      </article>
      <article class="chart-card">
        <h3>Monthly ISO 52016 energy needs</h3>
        <p class="chart-note">Monthly grouped comparison between baseline and all selected scenarios for heating and cooling.</p>
        <div id="isoNeedChart" class="chart"></div>
      </article>
      <article class="chart-card">
        <h3>Monthly UNI/TS 11300 primary energy</h3>
        <p class="chart-note">Monthly grouped comparison of total and heating primary energy for the baseline and selected scenarios.</p>
        <div id="uniChart" class="chart"></div>
      </article>
      <article class="chart-card">
        <h3>Annual comparison and savings</h3>
        <p class="chart-note">Grouped bars show the baseline and each selected scenario; dashed lines show savings against the baseline.</p>
        <div id="annualChart" class="chart"></div>
      </article>
      <article class="chart-card">
        <h3>Annual CO2 emissions and reduction</h3>
        <p class="chart-note">Operational CO2 is derived from final-energy carriers: delivered thermal energy is mapped to natural gas, grid imports to grid electricity, and on-site PV self-consumption to solar PV. Country aliases outside IT/DE fall back to EU emission factors.</p>
        <div id="co2Chart" class="chart"></div>
      </article>
    </section>

    <h2 class="section-title">Tables</h2>
    <section class="table-grid">
      {monthly_tables_html}
      {annual_table_html}
      {co2_table_html}
    </section>
  </main>

  <script>
    const reportData = {json.dumps(chart_payload)};
    const palette = {{
      p1: '#007F5F',
      p2: '#2B9348',
      p3: '#55A630',
      p4: '#80B918',
      p5: '#AACC00',
      p6: '#BFD200',
      p7: '#D4D700',
      p8: '#DDDF00',
      p9: '#EEEF20',
      p10: '#FFFF3F'
    }};
    const scenarioBarColors = [palette.p3, palette.p4, palette.p5, palette.p6, palette.p7, palette.p8, palette.p9, palette.p10];
    const scenarioLineColors = [palette.p4, palette.p5, palette.p6, palette.p7, palette.p8, palette.p9, palette.p10, palette.p2];

    function createChart(id, option) {{
      const chart = echarts.init(document.getElementById(id));
      chart.setOption(option);
      window.addEventListener('resize', () => chart.resize());
      return chart;
    }}

    function barColor(idx) {{
      return scenarioBarColors[idx % scenarioBarColors.length];
    }}

    function lineColor(idx) {{
      return scenarioLineColors[idx % scenarioLineColors.length];
    }}

    const temperatureSeries = [
      {{
        name: 'Baseline outdoor temperature',
        type: 'line',
        showSymbol: false,
        smooth: true,
        lineStyle: {{ width: 1.5, color: palette.p6 }},
        itemStyle: {{ color: palette.p6 }},
        data: reportData.temperature.baseline_t_ext
      }},
      {{
        name: 'Baseline operative temperature',
        type: 'line',
        showSymbol: false,
        smooth: true,
        lineStyle: {{ width: 2, color: palette.p1 }},
        itemStyle: {{ color: palette.p1 }},
        data: reportData.temperature.baseline_t_op
      }},
      ...reportData.temperature.scenarios.map((scenario, idx) => ({{
        name: `${{scenario.label}} operative temperature`,
        type: 'line',
        showSymbol: false,
        smooth: true,
        lineStyle: {{ width: 2, color: lineColor(idx) }},
        itemStyle: {{ color: lineColor(idx) }},
        data: scenario.t_op
      }}))
    ];

    createChart('temperatureChart', {{
      tooltip: {{ trigger: 'axis' }},
      legend: {{ top: 0 }},
      grid: {{ left: 56, right: 26, top: 48, bottom: 72 }},
      xAxis: {{
        type: 'category',
        data: reportData.hourly_labels,
        boundaryGap: false,
      }},
      yAxis: {{
        type: 'value',
        name: '°C',
      }},
      dataZoom: [
        {{ type: 'inside', start: 0, end: 12 }},
        {{ start: 0, end: 12, bottom: 16 }}
      ],
      series: temperatureSeries
    }});

    const isoSeries = [
      {{
        name: 'Baseline Q_H',
        type: 'bar',
        itemStyle: {{ color: palette.p1, borderColor: palette.p2, borderWidth: 1 }},
        data: reportData.iso_monthly.baseline_qh
      }},
      {{
        name: 'Baseline Q_C',
        type: 'line',
        smooth: true,
        lineStyle: {{ width: 2, color: palette.p2 }},
        itemStyle: {{ color: palette.p2 }},
        data: reportData.iso_monthly.baseline_qc
      }},
      ...reportData.iso_monthly.scenarios.flatMap((scenario, idx) => ([
        {{
          name: `${{scenario.label}} Q_H`,
          type: 'bar',
          itemStyle: {{ color: barColor(idx), borderColor: palette.p1, borderWidth: 0.6 }},
          data: scenario.qh
        }},
        {{
          name: `${{scenario.label}} Q_C`,
          type: 'line',
          smooth: true,
          lineStyle: {{ width: 2, color: lineColor(idx) }},
          itemStyle: {{ color: lineColor(idx) }},
          data: scenario.qc
        }}
      ]))
    ];

    createChart('isoNeedChart', {{
      tooltip: {{ trigger: 'axis' }},
      legend: {{ top: 0 }},
      grid: {{ left: 56, right: 24, top: 48, bottom: 46 }},
      xAxis: {{ type: 'category', data: reportData.months }},
      yAxis: {{ type: 'value', name: 'kWh' }},
      series: isoSeries
    }});

    const uniSeries = [
      {{
        name: 'Baseline total EP',
        type: 'bar',
        itemStyle: {{ color: palette.p1, borderColor: palette.p2, borderWidth: 1 }},
        data: reportData.uni_monthly.baseline_ep_total
      }},
      {{
        name: 'Baseline heating EP',
        type: 'line',
        smooth: true,
        lineStyle: {{ width: 2, color: palette.p2 }},
        itemStyle: {{ color: palette.p2 }},
        data: reportData.uni_monthly.baseline_ep_heat
      }},
      ...reportData.uni_monthly.scenarios.flatMap((scenario, idx) => ([
        {{
          name: `${{scenario.label}} total EP`,
          type: 'bar',
          itemStyle: {{ color: barColor(idx), borderColor: palette.p1, borderWidth: 0.6 }},
          data: scenario.ep_total
        }},
        {{
          name: `${{scenario.label}} heating EP`,
          type: 'line',
          smooth: true,
          lineStyle: {{ width: 2, color: lineColor(idx) }},
          itemStyle: {{ color: lineColor(idx) }},
          data: scenario.ep_heat
        }}
      ]))
    ];

    createChart('uniChart', {{
      tooltip: {{ trigger: 'axis' }},
      legend: {{ top: 0 }},
      grid: {{ left: 56, right: 24, top: 48, bottom: 46 }},
      xAxis: {{ type: 'category', data: reportData.months }},
      yAxis: {{ type: 'value', name: 'kWh' }},
      series: uniSeries
    }});

    const annualSeries = [
      {{
        name: 'Baseline',
        type: 'bar',
        itemStyle: {{ color: palette.p1, borderColor: palette.p2, borderWidth: 1 }},
        data: reportData.annual.baseline
      }},
      ...reportData.annual.scenarios.map((scenario, idx) => ({{
        name: scenario.label,
        type: 'bar',
        itemStyle: {{ color: barColor(idx) }},
        data: scenario.values
      }})),
      ...reportData.annual.scenarios.map((scenario, idx) => ({{
        name: `${{scenario.label}} saving %`,
        type: 'line',
        yAxisIndex: 1,
        smooth: true,
        lineStyle: {{ width: 2, type: 'dashed', color: lineColor(idx) }},
        itemStyle: {{ color: lineColor(idx) }},
        label: {{
          show: reportData.annual.scenarios.length === 1,
          formatter: (params) => params.value == null ? 'n.a.' : `${{params.value}}%`
        }},
        data: scenario.savings_pct
      }}))
    ];

    createChart('annualChart', {{
      tooltip: {{ trigger: 'axis', axisPointer: {{ type: 'shadow' }} }},
      legend: {{ top: 0 }},
      grid: {{ left: 56, right: 56, top: 52, bottom: 56 }},
      xAxis: {{ type: 'category', data: reportData.annual.labels }},
      yAxis: [
        {{ type: 'value', name: 'kWh' }},
        {{ type: 'value', name: 'Saving %', axisLabel: {{ formatter: '{{value}}%' }} }}
      ],
      series: annualSeries
    }});

    createChart('co2Chart', {{
      tooltip: {{ trigger: 'axis', axisPointer: {{ type: 'shadow' }} }},
      legend: {{ top: 0 }},
      grid: {{ left: 56, right: 56, top: 52, bottom: 56 }},
      xAxis: {{ type: 'category', data: reportData.co2.labels }},
      yAxis: [
        {{ type: 'value', name: 'tCO2eq/year' }},
        {{ type: 'value', name: 'Saving %', axisLabel: {{ formatter: '{{value}}%' }} }}
      ],
      series: [
        {{
          name: 'Annual emissions',
          type: 'bar',
          data: reportData.co2.emissions_ton.map((value, idx) => ({{
            value,
            itemStyle: {{ color: idx === 0 ? palette.p1 : barColor(idx - 1) }}
          }}))
        }},
        {{
          name: 'Reduction vs baseline',
          type: 'line',
          yAxisIndex: 1,
          smooth: true,
          lineStyle: {{ width: 2, type: 'dashed', color: palette.p2 }},
          itemStyle: {{ color: palette.p2 }},
          label: {{
            show: true,
            formatter: (params) => params.data == null ? 'n.a.' : `${{params.data}}%`
          }},
          data: reportData.co2.savings_pct
        }}
      ]
    }});
  </script>
</body>
</html>"""


def build_ecm_comparison_report_html(
    *,
    report_title: str,
    building_meta: dict[str, Any],
    scenario_meta: dict[str, Any],
    baseline_hourly: pd.DataFrame,
    scenario_hourly: pd.DataFrame,
    baseline_uni_results: dict[str, Any],
    scenario_uni_results: dict[str, Any],
) -> str:
    return build_ecm_multi_scenario_report_html(
        report_title=report_title,
        building_meta=building_meta,
        baseline_hourly=baseline_hourly,
        baseline_uni_results=baseline_uni_results,
        scenario_contexts=[
            {
                "scenario_meta": scenario_meta,
                "hourly_building": scenario_hourly,
                "primary_energy_uni11300": scenario_uni_results,
            }
        ],
    )
