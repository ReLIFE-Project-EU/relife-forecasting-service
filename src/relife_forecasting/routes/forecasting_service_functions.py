# forecasting_services.py
from __future__ import annotations

import copy
import itertools
import logging
from enum import Enum
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import pybuildingenergy as pybui
from fastapi import HTTPException
from pydantic import BaseModel, Field

try:
    from relife_forecasting.utils.retry import retry_on_transient_error
except Exception:
    from utils.retry import retry_on_transient_error

try:
    from pybuildingenergy.source.table_iso_16798_1 import (
        occupants_schedule_workdays as _PBE_OCCUPANTS_SCHEDULE_WORKDAYS,
    )
except Exception:
    _PBE_OCCUPANTS_SCHEDULE_WORKDAYS = {}

logger = logging.getLogger(__name__)

_BUILDING_TYPE_CLASS_ALIASES = {
    "Residential_single_family": "Residential_detached_house",
    "Residential_multi_family": "Residential_apartment",
    "single family house": "Residential_detached_house",
    "single-family house": "Residential_detached_house",
    "multi family house": "Residential_apartment",
    "multi-family house": "Residential_apartment",
    "office": "Office",
}
_SUPPORTED_BUILDING_TYPE_CLASSES = frozenset(_PBE_OCCUPANTS_SCHEDULE_WORKDAYS.keys()) or frozenset(
    {
        "Department_store",
        "Kindergarten",
        "Office",
        "Residential_apartment",
        "Residential_detached_house",
        "School",
    }
)


# =============================================================================
# JSON / Data utilities
# =============================================================================

def _numeric_array_to_list(values: Any) -> List[Any]:
    """1-D numeric array -> list of floats where NaN/inf become None (valid JSON)."""
    arr = np.asarray(values, dtype=float)
    out = arr.tolist()
    for i in np.flatnonzero(~np.isfinite(arr)):
        out[i] = None
    return out


def _finite_or_none(value: Any) -> Any:
    """Scalar float -> None when NaN/inf (JSON has no representation for them)."""
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def to_jsonable(obj: Any) -> Any:
    """
    Convert an arbitrary Python object into a JSON-serializable structure.

    This is a permissive converter intended for returning complex objects
    (numpy/pandas outputs) in API responses.
    """
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj

    if isinstance(obj, float):
        return _finite_or_none(obj)

    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]

    if isinstance(obj, np.ndarray):
        if obj.ndim == 1 and np.issubdtype(obj.dtype, np.number):
            return _numeric_array_to_list(obj)
        return to_jsonable(obj.tolist())

    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())

    if isinstance(obj, (pd.Series, pd.Index)):
        return to_jsonable(obj.to_numpy()) if obj.dtype != object else to_jsonable(obj.tolist())

    if isinstance(obj, pd.DataFrame):
        return {col: to_jsonable(obj[col].values) for col in obj.columns}

    try:
        return obj.tolist()
    except AttributeError:
        return str(obj)


def clean_and_jsonable(obj: Any) -> Any:
    """
    Convert complex objects (numpy/pandas/etc.) into JSON-safe structures.

    Compared to `to_jsonable`, this function makes an explicit effort to:
      - keep numeric arrays as floats
      - recursively sanitize object arrays
      - sanitize DataFrames into column-wise dicts
    """
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj

    if isinstance(obj, float):
        return _finite_or_none(obj)

    if isinstance(obj, dict):
        return {k: clean_and_jsonable(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple, set)):
        return [clean_and_jsonable(x) for x in obj]

    if isinstance(obj, np.ndarray):
        if obj.ndim == 1 and np.issubdtype(obj.dtype, np.number):
            return _numeric_array_to_list(obj)
        return [clean_and_jsonable(x) for x in obj.tolist()]

    if isinstance(obj, np.generic):
        if np.issubdtype(type(obj), np.number):
            return _finite_or_none(float(obj))
        return obj.item()

    if isinstance(obj, (pd.Series, pd.Index)):
        if obj.dtype != object and np.issubdtype(obj.dtype, np.number):
            return _numeric_array_to_list(obj.to_numpy())
        return [clean_and_jsonable(x) for x in obj.tolist()]

    if isinstance(obj, pd.DataFrame):
        return {col: clean_and_jsonable(obj[col].values) for col in obj.columns}

    try:
        return obj.tolist()
    except AttributeError:
        return str(obj)


def select_hourly_columns(hourly: pd.DataFrame, columns: Optional[str]) -> pd.DataFrame:
    """
    Keep only the requested hourly columns in an API response.

    ``columns`` is a comma-separated list (e.g. ``"Q_H,Q_C,Q_HC,T_op"``); None/empty keeps
    every column. pybuildingenergy >= 2.1 returns ~75 hourly columns (vs 6 before), so
    clients that need a few can ask for just those. Unknown names raise HTTP 422.
    """
    if columns is None or not str(columns).strip():
        return hourly
    wanted = [c.strip() for c in str(columns).split(",") if c.strip()]
    missing = [c for c in wanted if c not in hourly.columns]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown hourly_columns {missing}. Available: {sorted(map(str, hourly.columns))}",
        )
    return hourly[wanted]


def dict_to_df_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Convert a pandas DataFrame into a list of row dictionaries (records),
    which is often more convenient for JSON API responses.
    """
    return df.to_dict(orient="records")


def dataframe_to_records_safe(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Convert a DataFrame into JSON-safe records.

    Behavior:
      - If index is DatetimeIndex, it is preserved into a `timestamp` column.
      - Replaces inf/-inf with NaN, then NaN with None.
      - Converts datetime columns to ISO-like strings.
    """
    if isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index().rename(columns={"index": "timestamp"})
    else:
        df = df.reset_index(drop=True)

    df = df.replace([np.inf, -np.inf], np.nan)

    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].astype(str)

    # astype(object) is required: where() would keep NaN in float columns (invalid JSON).
    df = df.astype(object).where(pd.notnull(df), None)

    return df.to_dict(orient="records")


def normalize_building_type_class(building_type_class: Any) -> Any:
    """
    Map common local aliases to the canonical pybuildingenergy building type keys.
    """
    if building_type_class is None:
        return None

    raw_value = str(building_type_class).strip()
    if not raw_value:
        return raw_value

    if raw_value in _SUPPORTED_BUILDING_TYPE_CLASSES:
        return raw_value

    return _BUILDING_TYPE_CLASS_ALIASES.get(
        raw_value,
        _BUILDING_TYPE_CLASS_ALIASES.get(raw_value.lower(), raw_value),
    )


def prepare_bui_for_iso52016(bui: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize BUI fields that pybuildingenergy expects in canonical form.
    """
    bui_prepared = copy.deepcopy(bui)
    building = bui_prepared.get("building")

    if not isinstance(building, dict):
        return bui_prepared

    original_bt = building.get("building_type_class")
    normalized_bt = normalize_building_type_class(original_bt)
    if normalized_bt and normalized_bt != original_bt:
        logger.info(
            "Normalized building_type_class from '%s' to '%s' for ISO 52016.",
            original_bt,
            normalized_bt,
        )
        building["building_type_class"] = normalized_bt

    return bui_prepared


def drop_iso52016_warmup_rows(hourly: pd.DataFrame) -> pd.DataFrame:
    """
    Drop the warm-up rows pybuildingenergy prepends to its hourly output.

    The library builds the warm-up period by copying the December rows to the
    front of the weather data and returns them together with the simulated year,
    so annual totals count December twice. Warm-up rows are identified as copies
    of later rows, never by a fixed count: the length and month of the warm-up
    period belong to the library, not to us.

    The index is deliberately not required to be monotonic. On the leap-year EPW
    path the library keeps the original year labels from the weather file, and
    those files often carry a different year per month.
    """
    # pybuildingenergy >= 2.1 already returns a single year. A full-year frame has no
    # warm-up to drop, even when the index repeats a label (e.g. the DST fall-back hour
    # on the PVGIS path), so duplicates must not be read as warm-up copies.
    if len(hourly) in (8760, 8784):
        return hourly

    # Taken from the index values rather than Index.duplicated(), which caches
    # is_unique on the input and leaves the trimmed result reporting it stale.
    is_copy = hourly.index.to_series().duplicated(keep="last").to_numpy()
    n_copies = int(is_copy.sum())

    if n_copies:
        # The copies must be exactly the leading rows. Any other layout is a
        # shape we do not recognise, and guessing is how this bug happened.
        if not is_copy[:n_copies].all() or is_copy[n_copies:].any():
            raise ValueError(
                f"ISO 52016 returned {n_copies} duplicated timestamps that are not a "
                "leading block; refusing to guess which rows are warm-up."
            )
        hourly = hourly.iloc[n_copies:]

    # Catches a warm-up period the copy check missed, whatever its shape.
    if len(hourly) not in (8760, 8784):
        raise ValueError(
            f"ISO 52016 hourly output has {len(hourly)} rows; expected 8760 or 8784."
        )

    return hourly


def run_iso52016_simulation(
    bui: Dict[str, Any],
    *,
    weather_source: str,
    path_weather_file: Optional[str] = None,
    sankey_graph: bool = False,
):
    """
    Run ISO 52016 after normalizing building-type aliases used by this service.
    """
    bui_prepared = prepare_bui_for_iso52016(bui)
    building_type_class = (
        bui_prepared.get("building", {}).get("building_type_class")
        if isinstance(bui_prepared.get("building"), dict)
        else None
    )

    if (
        building_type_class
        and building_type_class not in _SUPPORTED_BUILDING_TYPE_CLASSES
    ):
        supported = ", ".join(sorted(_SUPPORTED_BUILDING_TYPE_CLASSES))
        raise HTTPException(
            status_code=422,
            detail=(
                "Unsupported building.building_type_class="
                f"'{building_type_class}'. Supported values for the installed "
                f"pybuildingenergy version are: {supported}."
            ),
        )

    kwargs: Dict[str, Any] = {
        "weather_source": weather_source,
        # The Sankey diagram is never generated by the service.
        "sankey_graph": False,
    }
    if path_weather_file is not None:
        kwargs["path_weather_file"] = path_weather_file

    try:
        hourly, annual = pybui.ISO52016.Temperature_and_Energy_needs_calculation(
            bui_prepared,
            **kwargs,
        )
    except KeyError as exc:
        detail = str(exc)
        if detail in {"'building'", "'building_type_class'"} or "building_type_class" in detail:
            supported = ", ".join(sorted(_SUPPORTED_BUILDING_TYPE_CLASSES))
            raise HTTPException(
                status_code=422,
                detail=(
                    "BUI must include building.building_type_class. Supported values "
                    f"for the installed pybuildingenergy version are: {supported}."
                ),
            ) from exc
        if "default profiles" in detail or "profili di default" in detail:
            supported = ", ".join(sorted(_SUPPORTED_BUILDING_TYPE_CLASSES))
            raise HTTPException(
                status_code=422,
                detail=(
                    "ISO 52016 category-profile lookup failed for "
                    f"building_type_class='{building_type_class}'. Supported values: "
                    f"{supported}."
                ),
            ) from exc
        raise

    hourly = drop_iso52016_warmup_rows(hourly)

    # The library sums these over the untrimmed rows, so they carry the same
    # double count. per_sqm is the total divided by the net floor area, so
    # scaling the total also scales it.
    for total_col, per_sqm_col, hourly_col in (
        ("Q_H_annual", "Q_H_annual_per_sqm", "Q_H"),
        ("Q_C_annual", "Q_C_annual_per_sqm", "Q_C"),
    ):
        old_total = float(annual.at[0, total_col])
        new_total = float(hourly[hourly_col].sum())
        annual.at[0, total_col] = new_total
        if old_total:
            annual.at[0, per_sqm_col] = float(annual.at[0, per_sqm_col]) * new_total / old_total

    return hourly, annual


# =============================================================================
# JSON -> internal pybuildingenergy structures
# =============================================================================

def json_to_internal_bui(bui_json: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert a JSON BUI representation into the internal format expected by pybuildingenergy.

    Note:
      - Some pybuildingenergy fields are expected to be numpy arrays (dtype=object).
      - This function converts specific adjacent_zones list fields into numpy arrays.
    """
    bui = copy.deepcopy(bui_json)

    for zone in bui.get("adjacent_zones", []):
        for key in (
            "area_facade_elements",
            "typology_elements",
            "transmittance_U_elements",
            "orientation_elements",
        ):
            if key in zone and isinstance(zone[key], list):
                zone[key] = np.array(zone[key], dtype=object)

    return bui


def json_to_internal_system(system_json: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert a JSON system representation into the internal format expected by pybuildingenergy.

    Note:
      All three DataFrame fields may arrive from the API in one of several JSON shapes:
        - list[dict] (records format, e.g. from explicit serialisation)
        - dict[str, list] (column-oriented format produced by to_jsonable())
        - list[dict] with a single wide row (legacy archetypes with 4/5 columns)
      Both shapes are handled by passing the value directly to pd.DataFrame(), which
      understands both.  The index is then assigned explicitly because to_jsonable()
      discards the row labels that pybuildingenergy expects.

      - `gen_outdoor_temp_data`: 1-row DataFrame; index = ["Generator curve"]
      - `heat_emission_data`: 5-row DataFrame; index = [
          "Max flow temperature HZ1", "Max Δθ flow / return HZ1",
          "Desired return temperature HZ1", "Desired load factor with ON-OFF for HZ1",
          "Minimum flow temperature for HZ1"]
      - `outdoor_temp_data`: 4-row DataFrame; index = [
          "Minimum outdoor temperature", "Maximum outdoor temperature",
          "Maximum flow temperature", "Minimum flow temperature"]
    """
    def _coerce_system_df(
        field_name: str,
        value: Any,
        expected_index: List[str],
        expected_columns: Optional[List[str]] = None,
        strict_rows: bool = True,
    ) -> pd.DataFrame:
        if isinstance(value, pd.DataFrame):
            return value

        if not isinstance(value, (list, dict)):
            logger.warning(
                "Invalid system payload for '%s': unsupported type '%s' (expected list or dict).",
                field_name,
                type(value).__name__,
            )
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Invalid '{field_name}': expected a JSON list or object compatible "
                    f"with a tabular structure, but got '{type(value).__name__}'."
                ),
            )

        try:
            df = pd.DataFrame(value)
        except (TypeError, ValueError) as exc:
            logger.warning(
                "Failed to convert '%s' into DataFrame: type=%s error=%s",
                field_name,
                type(value).__name__,
                exc,
            )
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Invalid '{field_name}': payload is not DataFrame-compatible "
                    f"({type(exc).__name__}: {exc})."
                ),
            ) from exc
        except Exception:
            logger.exception(
                "Unexpected error while converting '%s' into DataFrame (type=%s).",
                field_name,
                type(value).__name__,
            )
            raise

        expected_rows = len(expected_index)
        actual_rows = len(df)

        if strict_rows and actual_rows == 1 and len(df.columns) == expected_rows:
            # Legacy archetype payloads may encode emission/outdoor tables as one wide row.
            # pybuildingenergy accesses these tables via .loc[row_label, column_key], so keep
            # original column names and expand to the expected labeled index.
            wide_row = df.iloc[0].to_dict()
            df = pd.DataFrame(
                {str(col): [val] for col, val in wide_row.items()},
                index=expected_index,
            )
            actual_rows = len(df)

        if (
            strict_rows
            and expected_columns
            and len(expected_columns) == expected_rows
            and actual_rows == expected_rows
            and len(df.columns) == 1
        ):
            # Some normalization paths collapse tables into a single unnamed/value column.
            # Rebuild canonical columns required by pybuildingenergy's .loc(row, column) access.
            values = df.iloc[:, 0].tolist()
            df = pd.DataFrame(
                {col: [values[idx]] for idx, col in enumerate(expected_columns)},
                index=expected_index,
            )
            actual_rows = len(df)

        if strict_rows and actual_rows != expected_rows:
            logger.warning(
                "Invalid row count for '%s': expected=%d actual=%d columns=%d",
                field_name,
                expected_rows,
                actual_rows,
                len(df.columns),
            )
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Invalid '{field_name}': expected {expected_rows} rows, "
                    f"but got {actual_rows}."
                ),
            )

        if not strict_rows and actual_rows != expected_rows:
            logger.warning(
                "Unexpected row count for '%s': expected=%d actual=%d. "
                "Preserving backward compatibility.",
                field_name,
                expected_rows,
                actual_rows,
            )

        try:
            if strict_rows:
                df.index = expected_index
            else:
                df.index = [expected_index[0]] * actual_rows
        except (TypeError, ValueError) as exc:
            logger.warning(
                "Failed assigning expected index for '%s': expected_rows=%d actual_rows=%d error=%s",
                field_name,
                expected_rows,
                actual_rows,
                exc,
            )
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Invalid '{field_name}': cannot assign expected index "
                    f"for {actual_rows} rows ({type(exc).__name__}: {exc})."
                ),
            ) from exc
        except Exception:
            logger.exception(
                "Unexpected error while assigning index for '%s': expected_rows=%d actual_rows=%d",
                field_name,
                expected_rows,
                actual_rows,
            )
            raise

        return df

    system = copy.deepcopy(system_json)

    if "gen_outdoor_temp_data" in system:
        system["gen_outdoor_temp_data"] = _coerce_system_df(
            "gen_outdoor_temp_data",
            system["gen_outdoor_temp_data"],
            ["Generator curve"],
            strict_rows=False,
        )

    if "heat_emission_data" in system:
        system["heat_emission_data"] = _coerce_system_df(
            "heat_emission_data",
            system["heat_emission_data"],
            [
                "Max flow temperature HZ1",
                "Max Δθ flow / return HZ1",
                "Desired return temperature HZ1",
                "Desired load factor with ON-OFF for HZ1",
                "Minimum flow temperature for HZ1",
            ],
            expected_columns=[
                "θH_em_flw_max_sahz_i",
                "ΔθH_em_w_max_sahz_i",
                "θH_em_ret_req_sahz_i",
                "βH_em_req_sahz_i",
                "θH_em_flw_min_tz_i",
            ],
            strict_rows=True,
        )

    if "outdoor_temp_data" in system:
        system["outdoor_temp_data"] = _coerce_system_df(
            "outdoor_temp_data",
            system["outdoor_temp_data"],
            [
                "Minimum outdoor temperature",
                "Maximum outdoor temperature",
                "Maximum flow temperature",
                "Minimum flow temperature",
            ],
            expected_columns=[
                "θext_min_sahz_i",
                "θext_max_sahz_i",
                "θem_flw_max_sahz_i",
                "θem_flw_min_sahz_i",
            ],
            strict_rows=True,
        )

    return system


# =============================================================================
# Validation helpers
# =============================================================================

def validate_bui_and_system(bui: Dict[str, Any], system: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate both BUI (building input) and HVAC system configuration.

    Steps:
      1) If available, run `pybui.check_heating_system_inputs(system)` to normalize/validate HVAC inputs.
      2) Run `pybui.sanitize_and_validate_BUI(bui, fix=True)` to auto-fix some issues.
      3) Run `pybui.sanitize_and_validate_BUI(bui_fixed, fix=False)` to validate without fixes.
      4) If any ERROR-level issues are found, raise HTTP 422.

    Returns:
      A dict containing fixed/checked objects and validation reports/messages.
    """
    system_messages: List[str] = []
    # Normalize legacy/JSON system payloads before pybuildingenergy checks.
    system_checked = json_to_internal_system(system)

    try:
        res_sys = pybui.check_heating_system_inputs(system_checked)
        system_checked = res_sys["config"]
        system_messages.extend(res_sys.get("messages", []))
    except AttributeError:
        system_messages.append(
            "Function 'check_heating_system_inputs' is not available in the installed "
            "pybuildingenergy version: HVAC inputs are not validated automatically."
        )

    # Some pybuildingenergy versions return JSON-like lists for *_data tables in
    # the checked config; normalize again to preserve DataFrame semantics.
    system_checked = json_to_internal_system(system_checked)

    bui_fixed, report_fixed = pybui.sanitize_and_validate_BUI(bui, fix=True)
    bui_checked, issues = pybui.sanitize_and_validate_BUI(bui_fixed, fix=False)

    errors = [e for e in issues if e.get("level") == "ERROR"]
    if errors:
        raise HTTPException(
            status_code=422,
            detail={
                "msg": "Errors in BUI model.",
                "errors": errors,
                "system_messages": system_messages,
            },
        )

    return {
        "bui_fixed": bui_fixed,
        "bui_checked": bui_checked,
        "system_checked": system_checked,
        "bui_report_fixed": report_fixed,
        "bui_issues": issues,
        "system_messages": system_messages,
    }


# =============================================================================
# Simulation worker (multiprocessing-safe)
# =============================================================================

def simulate_building_worker(building_name: str, bui: dict, system: dict) -> Dict[str, Any]:
    """
    Multiprocessing worker: simulate a single building (ISO 52016 + ISO 15316).

    Returns:
      {
        "name": str,
        "status": "ok"|"error",
        "summary": {...},
        "hourly": <jsonable>,
        "annual": <jsonable>,
        "system": <jsonable>
      }
    """
    try:
        # Same normalisation as /simulate: the HVAC input must be turned into the
        # structure pybuildingenergy expects (dataframes), not used as stored.
        validation = validate_bui_and_system(bui, system)
        bui = validation["bui_checked"]
        system = validation["system_checked"]

        @retry_on_transient_error()
        def _run_worker_pvgis():
            return run_iso52016_simulation(
                bui,
                weather_source="pvgis",
            )

        hourly_sim, annual_results_df = _run_worker_pvgis()

        calc = pybui.HeatingSystemCalculator(system)
        calc.load_csv_data(hourly_sim)
        df_system = calc.run_timeseries()

        heating_kWh = hourly_sim.loc[hourly_sim["Q_HC"] > 0, "Q_HC"].sum() / 1000
        cooling_kWh = -hourly_sim.loc[hourly_sim["Q_HC"] < 0, "Q_HC"].sum() / 1000
        area = bui.get("building", {}).get("net_floor_area")

        summary = {
            "name": building_name,
            "heating_kWh": heating_kWh,
            "cooling_kWh": cooling_kWh,
            "area": area,
            "heating_kWh_m2": heating_kWh / area if area else None,
            "cooling_kWh_m2": cooling_kWh / area if area else None,
        }

        return {
            "name": building_name,
            "status": "ok",
            "summary": summary,
            "hourly": clean_and_jsonable(hourly_sim),
            "annual": clean_and_jsonable(annual_results_df),
            "system": clean_and_jsonable(df_system),
        }

    except Exception as e:
        return {"name": building_name, "status": "error", "error": str(e)}


# =============================================================================
# ECM helpers (U-values manipulation)
# =============================================================================

def classify_surface(surface: Dict[str, Any]) -> Optional[str]:
    """
    Classify a building surface based on simplified geometric/type rules.

    Returns:
      - "roof"   for opaque surfaces with tilt=0 and azimuth=0
      - "slab"   for opaque ground slabs (tilt=0, azimuth=0, typically sky_view_factor=0)
      - "wall"   for opaque surfaces with tilt=90
      - "window" for transparent surfaces with tilt=90
      - None     for non-matching surfaces
    """
    s_type = surface.get("type")
    orientation = surface.get("orientation", {}) or {}
    tilt = orientation.get("tilt")
    azimuth = orientation.get("azimuth")
    name = str(surface.get("name") or "").lower()
    sky_view = surface.get("sky_view_factor")

    if s_type == "opaque" and tilt == 0 and azimuth == 0:
        if ("slab" in name) or ("ground" in name) or (sky_view == 0):
            return "slab"
        return "roof"

    if s_type == "opaque" and tilt == 90:
        return "wall"

    if s_type == "transparent" and tilt == 90:
        return "window"

    return None


def scale_bui_floor_area(
    bui: Dict[str, Any],
    new_floor_area: float,
    *,
    rel_tol: float = 1e-9,
) -> Dict[str, Any]:
    """
    Return a copy of ``bui`` resized to ``new_floor_area`` (m²).

    The building keeps its footprint shape, height and number of floors, so every
    plan-view length grows by ``s = sqrt(k)`` with ``k = new_area / old_area``:

      - ``net_floor_area``, ``volume``, roof and slab areas, capacities -> x k
      - ``exposed_perimeter``, thermal-bridge length / total (W/K)  -> x s
      - opaque vertical walls and windows (area; window width)      -> x s

    The volume (area x height) therefore scales with k. If ``new_floor_area``
    equals the BUI value the BUI is returned unchanged (still as a copy).
    """
    scaled = copy.deepcopy(bui)
    building = scaled.get("building")
    old_area = building.get("net_floor_area") if isinstance(building, dict) else None
    if not isinstance(old_area, (int, float)) or old_area <= 0:
        raise ValueError("BUI has no positive building.net_floor_area to scale from.")
    if not isinstance(new_floor_area, (int, float)) or new_floor_area <= 0:
        raise ValueError("floor_area must be a positive number.")

    k = float(new_floor_area) / float(old_area)
    if abs(k - 1.0) <= rel_tol:
        return scaled
    s = k ** 0.5

    building["net_floor_area"] = float(new_floor_area)
    if isinstance(building.get("volume"), (int, float)):
        building["volume"] *= k
    if isinstance(building.get("exposed_perimeter"), (int, float)):
        building["exposed_perimeter"] *= s

    for surface in scaled.get("building_surface", []) or []:
        kind = classify_surface(surface)
        if kind in ("roof", "slab"):
            factor = k
        elif kind in ("wall", "window"):
            factor = s
        else:
            continue
        if isinstance(surface.get("area"), (int, float)):
            surface["area"] *= factor
        if kind == "window" and isinstance(surface.get("width"), (int, float)):
            surface["width"] *= s

    # Thermal bridges are linear: their total (W/K) and length follow the plan lengths.
    construction = (scaled.get("building_parameters") or {}).get("construction")
    if isinstance(construction, dict):
        for key in ("thermal_bridge_heat_W_K", "thermal_bridge_length_m"):
            if isinstance(construction.get(key), (int, float)):
                construction[key] *= s

    capacities = (scaled.get("building_parameters") or {}).get("system_capacities")
    if isinstance(capacities, dict):
        for key in ("heating_capacity", "cooling_capacity"):
            if isinstance(capacities.get(key), (int, float)):
                capacities[key] *= k

    return scaled


def archetype_bui_with_floor_area(
    bui: Dict[str, Any], floor_area: Optional[float]
) -> Dict[str, Any]:
    """Archetype BUI as-is when ``floor_area`` is None/unchanged, else rescaled (HTTP 422 if invalid)."""
    if floor_area is None:
        return bui
    try:
        return scale_bui_floor_area(bui, floor_area)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def apply_u_values_to_bui(
    bui: Dict[str, Any],
    use_roof: bool,
    use_wall: bool,
    use_window: bool,
    u_roof: Optional[float],
    u_wall: Optional[float],
    u_window: Optional[float],
    use_slab: bool = False,
    u_slab: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Return a deep-copied BUI with updated U-values for the selected surface categories.
    """
    bui_copy = copy.deepcopy(bui)

    for surface in bui_copy.get("building_surface", []):
        kind = classify_surface(surface)

        if kind == "roof" and use_roof and u_roof is not None:
            surface["u_value"] = float(u_roof)
        elif kind == "wall" and use_wall and u_wall is not None:
            surface["u_value"] = float(u_wall)
        elif kind == "window" and use_window and u_window is not None:
            surface["u_value"] = float(u_window)
        elif kind == "slab" and use_slab and u_slab is not None:
            surface["u_value"] = float(u_slab)

    return bui_copy


def build_uvalue_scenarios(
    u_roof: Optional[float],
    u_wall: Optional[float],
    u_window: Optional[float],
    u_slab: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Generate all non-empty combinations of requested U-value interventions.

    Returns:
      A list of scenario specs, each containing:
        - id
        - use_roof/use_wall/use_window/use_slab
        - label
    """
    u_map = {"roof": u_roof, "wall": u_wall, "window": u_window, "slab": u_slab}
    active_types = [k for k, v in u_map.items() if v is not None]

    if not active_types:
        return []

    scenarios_spec: List[Dict[str, Any]] = []
    for r in range(1, len(active_types) + 1):
        for subset in itertools.combinations(active_types, r):
            subset_set = set(subset)
            use_roof = "roof" in subset_set
            use_wall = "wall" in subset_set
            use_window = "window" in subset_set
            use_slab = "slab" in subset_set

            label_parts: List[str] = []
            if use_roof:
                label_parts.append(f"roof U={u_roof}")
            if use_wall:
                label_parts.append(f"walls U={u_wall}")
            if use_window:
                label_parts.append(f"windows U={u_window}")
            if use_slab:
                label_parts.append(f"slab U={u_slab}")

            scenarios_spec.append(
                {
                    "id": "+".join(sorted(subset_set)),
                    "use_roof": use_roof,
                    "use_wall": use_wall,
                    "use_window": use_window,
                    "use_slab": use_slab,
                    "label": ", ".join(label_parts),
                }
            )

    return scenarios_spec


def apply_heat_pump_to_system(system: Dict[str, Any], cop: float = 3.2) -> Dict[str, Any]:
    """
    Return a deep-copied system dict updated to represent a heat pump generator.

    Notes:
      - Adds generator metadata and a COP value.
      - Sets a parametric efficiency model with eta_max / eta_no_cond expressed in %.
    """
    sys_copy = copy.deepcopy(system)
    sys_copy["generator_type"] = "heat_pump"
    sys_copy["heat_pump_cop"] = float(cop)
    sys_copy["efficiency_model"] = "parametric"
    sys_copy["eta_max"] = float(cop) * 100.0
    sys_copy["eta_no_cond"] = float(cop) * 100.0
    return sys_copy


# =============================================================================
# CO2 / emissions models & business logic
# =============================================================================

class EnergySource(str, Enum):
    """Supported energy sources for emissions accounting."""
    GRID_ELECTRICITY = "grid_electricity"
    NATURAL_GAS = "natural_gas"
    LPG = "lpg"
    DIESEL = "diesel"
    BIOMASS = "biomass"
    DISTRICT_HEATING = "district_heating"
    SOLAR_PV = "solar_pv"
    WIND = "wind"
    HEAT_PUMP_ELECTRIC = "heat_pump_electric"


EMISSION_FACTORS: Dict[str, Dict[str, float]] = {
    "IT": {
        "grid_electricity": 0.280,
        "natural_gas": 0.202,
        "lpg": 0.234,
        "diesel": 0.267,
        "biomass": 0.030,
        "district_heating": 0.180,
        "solar_pv": 0.040,
        "wind": 0.012,
        "heat_pump_electric": 0.070,
    },
    "EU": {
        "grid_electricity": 0.255,
        "natural_gas": 0.202,
        "lpg": 0.234,
        "diesel": 0.267,
        "biomass": 0.030,
        "district_heating": 0.150,
        "solar_pv": 0.040,
        "wind": 0.012,
        "heat_pump_electric": 0.064,
    },
    "DE": {
        "grid_electricity": 0.420,
        "natural_gas": 0.202,
        "lpg": 0.234,
        "diesel": 0.267,
        "biomass": 0.030,
        "district_heating": 0.200,
        "solar_pv": 0.040,
        "wind": 0.012,
        "heat_pump_electric": 0.105,
    },
}


class ScenarioInput(BaseModel):
    """Input payload for a single scenario emissions calculation."""
    name: str = Field(..., description="Scenario name")
    energy_source: EnergySource = Field(..., description="Energy source")
    annual_consumption_kwh: float = Field(..., gt=0, description="Annual consumption [kWh]")
    country: str = Field("IT", description="Country code (IT, EU, DE)")


class MultiScenarioInput(BaseModel):
    """Input payload for comparing multiple scenarios (first scenario is baseline)."""
    scenarios: List[ScenarioInput] = Field(..., min_length=1, max_length=10)


class EmissionResult(BaseModel):
    """Response model for a single emissions calculation."""
    name: str
    energy_source: str
    annual_consumption_kwh: float
    emission_factor_kg_per_kwh: float
    annual_emissions_kg_co2eq: float
    annual_emissions_ton_co2eq: float
    equivalent_trees: int
    equivalent_km_car: int


class SavingResult(BaseModel):
    """Response model for savings vs. baseline."""
    scenario_name: str
    absolute_kg_co2eq: float
    absolute_ton_co2eq: float
    percentage: float


class ComparisonResult(BaseModel):
    """Response model for a multi-scenario comparison."""
    baseline: EmissionResult
    scenarios: List[EmissionResult]
    best_scenario: str
    savings: List[SavingResult]


class InterventionInput(BaseModel):
    """Input payload to evaluate a retrofit intervention impact on emissions."""
    current_consumption_kwh: float = Field(..., gt=0, description="Current consumption [kWh/year]")
    current_source: EnergySource = Field(..., description="Current energy source")
    energy_reduction_percentage: float = Field(0, ge=0, le=100, description="Consumption reduction [%]")
    new_source: Optional[EnergySource] = Field(None, description="New energy source (optional)")
    new_consumption_kwh: Optional[float] = Field(None, description="New annual consumption (optional)")
    country: str = Field("IT", description="Country code for emission factors (IT, EU, DE)")


def calculate_emissions(
    energy_source: Union[EnergySource, str],
    annual_consumption_kwh: float,
    country: str = "IT",
) -> Dict[str, float]:
    """
    Compute CO2e emissions and practical equivalent metrics.

    Returns:
      {
        "emission_factor": float,
        "annual_emissions_kg": float,
        "annual_emissions_ton": float,
        "equivalent_trees": int,
        "equivalent_km_car": int
      }
    """
    if country not in EMISSION_FACTORS:
        country = "IT"

    source_key = energy_source.value if isinstance(energy_source, EnergySource) else str(energy_source)

    emission_factor = EMISSION_FACTORS[country].get(
        source_key,
        EMISSION_FACTORS[country]["grid_electricity"],
    )

    annual_emissions_kg = annual_consumption_kwh * emission_factor
    annual_emissions_ton = annual_emissions_kg / 1000.0

    # Practical equivalents (heuristics)
    equivalent_trees = int(annual_emissions_kg / 21.0)   # ~21 kg CO2 per tree per year
    equivalent_km_car = int(annual_emissions_kg / 0.120) # ~120 g CO2 per km

    return {
        "emission_factor": emission_factor,
        "annual_emissions_kg": annual_emissions_kg,
        "annual_emissions_ton": annual_emissions_ton,
        "equivalent_trees": equivalent_trees,
        "equivalent_km_car": equivalent_km_car,
    }


def calculate_savings(baseline_emissions: float, scenario_emissions: float) -> Dict[str, float]:
    """
    Compute absolute and relative savings between a baseline and an alternative scenario.
    """
    absolute_saving = baseline_emissions - scenario_emissions
    percentage_saving = (absolute_saving / baseline_emissions * 100.0) if baseline_emissions > 0 else 0.0

    return {
        "absolute_kg_co2eq": round(absolute_saving, 2),
        "absolute_ton_co2eq": round(absolute_saving / 1000.0, 3),
        "percentage": round(percentage_saving, 1),
    }
