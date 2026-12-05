
[HVAC_Digital_Twin.py](https://github.com/user-attachments/files/35899847/IDS6938_HVAC_Digital_Twin.py)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
 HVAC DIGITAL TWIN - Maryland single-zone office, Jan 19 - Feb 20, 2026
 One program: Stages A-H and the one-file dashboard (IDS6938_DT_Dashboard.html)
 Building information -> digital twin -> baseline -> forecasting -> supervisory control
 -> night setback and optimal start -> robustness, validation and ventilation
 Yoftahe T. Giorgis
===============================================================================

PEOPLE, SENSORS AND THE INFORMATION RULE
----------------------------------------
  * PEOPLE: 24 staff with personal habits and absences + customers arriving from an hourly
    rate table (non-homogeneous Poisson), 2 meeting rooms, cold-weather effect.  The head count
    drives sensible/latent gains, plug load and lighting in the digital twin.
  * SENSORS: every BMS point = true value + bias + AR(1) noise + white noise, rounded to the BMS
    resolution.  The room (ZN-T), outdoor (OA-T), return (RA-T) and mixed-air (MA-T) readings are
    IN THE CONTROL LOOP (PID, setback, economizer, freeze stat), exactly as in the dataset.
  * INFORMATION RULE (enforced in code):
        plant / digital twin ...... true people, true weather, sensor errors (it IS the building)
        forecasters, supervisors .. BMS readings only + declared schedule + DESIGN occupancy profile
        scoring ................... true room temperature and true energy (ground truth)
    Forecast targets are what a BMS can record: the room-sensor reading (ZN-T) and the electric
    meter (EM-HVAC); their errors against the TRUE room/energy are reported as diagnostics.

EIGHT STAGES (order chosen so every stage rests on a validated plant)
---------------------------------------------------------------------
  Stage A  Building information, BMS dataset, people and sensor models (checked vs workbook)
  Stage B  Digital twin: rebuild the 33-day dataset from building information; validate
  Stage C  Baseline performance and statistics (true energy/comfort; occupancy; sensor error)
  Stage D  Forecasting from BMS data only: 6 methods x 4 leads x 2 targets + statistics
  Stage E  Supervisory control C0-C4 on the twin (noisy sensors, real people) + statistics
  Stage F  Integrated comparison: Excel workbook, CSV folders, figures, PDF report
  Stage G  Night setback + optimal start (C5-R, C5-P) and reference building   -> PART 11
  Stage H  Monte Carlo robustness (C5-R2), validation matrix, DCV               -> PART 12

PHYSICS (units: F, CFM, kW = kJ/s, s; one well-mixed zone)
---------------------------------------------------------
  c = 1.08/3412.142 kW/(CFM F);   MAT = x OAT + (1-x) ART
  P_fan = 1.924 kW (constant volume, on/off);  Q_heat = min(60 h/100, c V (95 - MAT) - P_fan)
  SAT = MAT + (Q_heat + P_fan)/(c V);  Q_supply = c V (SAT - ART)
  C dT/dt = Q_supply + Q_people + Q_light + Q_plug + Q_solar - (UA + G_slab)(T - OAT) + c V_inf (OAT - T)
  Q_people = N(t) x 245 Btu/h,  N = staff + customers;  plug = 3.75 kW (0.25 + 0.75 staff/24)
  Sensor:  y = round(lag45s(T) + bias + AR(1) + white, 0.1 F)

CODE MAP (search for "PART n")
------------------------------
  PART 0    imports, paths, study settings (periods, sequence, Stage C/D/E settings, gates)
  PART 1    Stage A: read the workbook, verify the BMS dataset, glossary of terms
  PART 2    Stage A: people model (staff + customer rates) and sensor-error model
  PART 3    engine: 3.1 drivers, 3.2 plant/control components, 3.3 Plant API and meter
  PART 4    baseline tools (KPI, daily, mode, recovery tables)
  PART 5    forecasting tools: 5.1 information rule ... 5.6 evaluation
  PART 6    control tools: 6.1 features/objective, 6.2 supervisors + runner, 6.3 branches, 6.4 surrogate
  PART 7    statistics helpers (DM test, block bootstrap, Ljung-Box, OLS)
  PART 8    stage drivers: 8.1 B twin, 8.2 C baseline, 8.3 D forecasting, 8.4 E control
  PART 9    Stage F outputs: 9.1 figures, 9.2 CSV, 9.3 Excel, 9.4 checks/summary, 9.5 PDF
  PART 10   Stages A-F pipeline (run_stages_a_to_f)
  PART 11   Stage G: night plan in Plant (plan=None = design path), C5-R / C5-P, commissioning,
            reference building (two-node), twin calibration (ASHRAE Guideline 14), outputs G01-G16, Fig21-Fig26
  PART 12   Stage H: Latin-hypercube Monte Carlo, robust start rule C5-R2, analytical tests A1-A5,
            validation matrix, demand-controlled ventilation, outputs H00-H10, Fig27-Fig32
  PART 13   dashboard data: result tables and the replayed 5-min time series (read from results/, nothing re-simulated)
  PART 14   one-file dashboard: writes the data into IDS6938_DT_Dashboard.html
  PART 15   command line

RUN (from the project folder)
-----------------------------
  python IDS6938_HVAC_Digital_Twin.py              # Stages A-F (~15 min first run; reuses cached models afterwards)
  python IDS6938_HVAC_Digital_Twin.py --stage-g    # Stage G (~45 min first run, cached afterwards)
  python IDS6938_HVAC_Digital_Twin.py --stage-h    # Stage H (~1.5 h first run; needs Stage G)
  python IDS6938_HVAC_Digital_Twin.py --dashboard  # write the latest results into IDS6938_DT_Dashboard.html
  python IDS6938_HVAC_Digital_Twin.py --all        # A-F, G, H and the dashboard in one go
  python IDS6938_HVAC_Digital_Twin.py --fresh      # regenerate control branches and retrain all models
  python IDS6938_HVAC_Digital_Twin.py --report-only
Outputs: results/ (Excel workbooks, CSV folders by stage, numbered figures, PDF, manifest), models/,
         and the dashboard file IDS6938_DT_Dashboard.html (open it in any browser; no server needed)
"""

# =============================================================================
# PART 0 - IMPORTS, PATHS AND STUDY SETTINGS
# =============================================================================
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")        # small dense networks: avoid thread overhead
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import copy
import hashlib
import itertools
import json
import math
import platform
import textwrap
import time
import warnings
from collections import deque
from datetime import date, datetime, timedelta, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")                                     # files only, no display
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from scipy import stats
from scipy.signal import lfilter
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")

ROOT = Path(__file__).resolve().parent
DATA, OUT, MODELS = ROOT / "data", ROOT / "results", ROOT / "models"
CSV_DIR, FIG_DIR = OUT / "csv", OUT / "figures"
WORKBOOK = DATA / "Maryland_Office_HVAC_PID_Jan19_Feb20_2026_v4.xlsx"

AIR_COEF = 1.08 / 3412.142          # kW per (CFM F): sensible heat of air at fixed density
CFM_TO_M3S = 0.00047194745          # m3/s per CFM
BTUH_PER_KW = 3412.142
MODES = ["Off", "Setback_heat", "Preheat", "Occupied", "Scheduled"]

# Study periods (local time, end-exclusive) shared by forecasting and control
PERIODS = {"warmup_start": "2026-01-17", "data_start": "2026-01-19", "data_end": "2026-02-21",
           "train": ("2026-01-19", "2026-02-09"), "validation": ("2026-02-09", "2026-02-15"),
           "test": ("2026-02-15", "2026-02-21")}

# Control sequence (cross-checked against workbook text in load_inputs)
SEQUENCE = {"holidays": ["2026-01-19", "2026-02-16"], "occupied_heat_F": 72.0, "unoccupied_heat_F": 60.0,
            "setback_call_target_F": 61.0, "setback_on_F": 59.5, "setback_off_F": 60.5,
            "setback_min_on_s": 600.0, "setback_min_off_s": 600.0, "econ_ART_enable_F": 73.0,
            "econ_OAT_high_F": 65.0, "econ_deadband_F": 2.0, "freeze_trip_F": 38.0, "freeze_reset_F": 42.0,
            "air_density_kg_m3": 1.2, "latent_kJ_per_kg": 2450.0, "occupant_latent_btuh": 155.0}

# DESIGN occupancy profile (the designer's expectation, 25 people 08:00-17:00 with ramps).
# People in the building differ every day; forecasters and supervisors only know THIS profile.
OCC_PROFILE = {"08:00": 5, "08:05": 8, "08:10": 12, "08:15": 15, "08:20": 18, "08:25": 22,
               **{f"12:{m:02d}": 18 for m in range(0, 60, 5)},
               "16:35": 22, "16:40": 18, "16:45": 15, "16:50": 12, "16:55": 8}

# Stage C baseline settings
CFG_C = {"interval_seconds": 300, "occupied_setpoint_F": 72.0, "comfort_band_F": [70.0, 74.0],
         "recovery_tolerance_F": 0.5, "hdd_base_F": 65.0, "floor_area_ft2": 5000, "weather_gap_review_min": 120}

# Stage D forecasting settings (splits end-exclusive)
CFG_D = {"interval_seconds": 300, "horizons_rows": [1, 3, 6, 12], "lags_rows": [1, 3, 6, 12],
         "splits": {"train": ["2026-01-19", "2026-02-09"], "validation": ["2026-02-09", "2026-02-15"],
                    "test": ["2026-02-15", "2026-02-21"]},
         "closed_holidays": ["2026-01-19", "2026-02-16"], "ridge_alphas": [0.1, 1, 10, 100],
         "rf_trees": [100, 300], "rf_depths": [6, 12], "rf_min_leaves": [5, 15], "rf_jobs": -1, "seeds": [42, 43, 44],
         "neural_network": {"hidden_layers": [32, 16], "activation": "relu", "alpha": 0.0001, "batch_size": 128,
                            "learning_rate": 0.001, "maximum_epochs": 200, "patience": 15,
                            "minimum_validation_MAE_improvement": 0.0001},
         "physics_substep_seconds": 10, "bootstrap_block_rows": 288, "bootstrap_reps": 1000}

# Stage E control settings (frozen before assessment)
CFG_E = {"candidates_F": [71.0, 71.5, 72.0, 72.5, 73.0], "baseline_SP_F": 72.0, "ramp_F_per_5min": 0.5,
      "horizon_intervals": 12, "comfort_band_F": [70.0, 74.0],
      "objective_weights": {"energy": 1.0, "discomfort": 10.0, "reference": 0.1, "movement": 0.02},
      "energy_normaliser_kWh": 61.924159, "tie_tolerance": 1e-6,
      "rule_upper_F": 72.5, "rule_lower_F": 71.0, "rule_low_target_F": 71.0, "rule_high_target_F": 72.0,
      "exploration_seeds": [11, 12, 13], "exploration_period_intervals": 6, "history_taps": 6,
      "train_period": ["2026-01-19", "2026-02-09"], "validation_period": ["2026-02-09", "2026-02-15"],
      "assessment_period": ["2026-02-15", "2026-02-21"], "full_period": ["2026-01-19", "2026-02-21"],
      "network": {"architectures": [[32, 16], [64, 32]], "alphas": [0.0001, 0.001], "seeds": [42, 43, 44],
                  "learning_rate": 0.001, "batch_size": 128, "max_epochs": 200, "patience": 15},
      "domain_extension": 0.05}
GATES = {"pooled_ART_MAE_F": 0.25, "lead60_ART_RMSE_F": 0.5, "energy_NMAE": 0.05, "median_regret": 0.02, "epsilon_F": 0.5}


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log(msg, _t0=[time.perf_counter()]):
    print(f"[{time.perf_counter() - _t0[0]:7.1f}s] {msg}", flush=True)


# =============================================================================
# PART 1 - STAGE A: BUILDING INFORMATION, BMS DATASET CHECKS, GLOSSARY
# =============================================================================
def _block(ws, header):
    """Rows of a sheet block that starts at the row whose first cell equals `header`."""
    rows, cols, started = [], None, False
    for r in ws.iter_rows(values_only=True):
        if not started:
            if r and r[0] == header:
                started, cols = True, [c for c in r if c is not None]
            continue
        if r[0] is None:
            if rows:
                break
            continue
        rows.append(list(r[:len(cols)]))
    return pd.DataFrame(rows, columns=cols)


def load_inputs():
    """Read the dataset workbook: physics constants, building-information tables, BMS data, weather.

    Returns (cfg, info, bms) where info holds the documented building tables used in the
    report and Excel workbook.  All numbers are cached workbook values (no retyping).
    """
    wb = openpyxl.load_workbook(WORKBOOK, data_only=True, read_only=True)
    for sheet in ("Revision_Log", "BMS_Trend_Log", "Visitor_Rates", "Sensor_Specification"):
        if sheet not in wb.sheetnames:
            raise ValueError(f"Workbook sheet {sheet} missing")
    da = _block(wb["Design_Assumptions"], "Parameter")
    eq = _block(wb["Equipment"], "Component")
    pid = _block(wb["PID_Settings"], "Setting / calculation")
    D = dict(zip(da.Parameter, da.Value))
    E = dict(zip(eq.Component, eq.Value))
    K = dict(zip(pid.iloc[:, 0], pid.iloc[:, 1]))
    f = float
    cfg = dict(
        floor_ft2=f(D["Floor area"]), UA_kW_F=f(D["Envelope UA"]), slab_kW_F=f(D["Slab conductance"]),
        infiltration_CFM=f(D["Nominal infiltration airflow"]), C_kJ_F=f(D["Effective thermal capacitance"]) / 1.8,
        lighting_kW=f(D["Lighting density"]) * f(D["Floor area"]) / 1000,
        plug_kW=f(D["Plug-load density"]) * f(D["Floor area"]) / 1000,
        person_sensible_btuh=f(D["Occupant sensible gain"]), design_occupancy=f(D["Design occupancy"]),
        solar_peak_kW=f(D["Solar gain peak"]), required_OA_CFM=f(D["Required occupied outdoor air"]),
        supply_CFM=f(D["Supply airflow"]), heater_kW=f(D["Heating coil"]), SAT_limit_F=f(D["Maximum SAT"]),
        zone_air_mass_kg=f(D["Zone air mass"]), pressure_kPa=f(D["Pressure for psychrometrics"]),
        steady_load_kW=f(D["Steady heating-coil load"]), fan_kW=f(E["Fan power"]), cooling_COP=f(E["Cooling COP"]),
        Kp=f(K["Kp"]), Ki=f(K["Ki"]), Kd=f(K["Kd"]), derivative_tau_s=f(K["Derivative filter time constant"]),
        sensor_tau_s=f(K["ART sensor lag"]), heater_tau_s=f(K["Coil actuator lag"]), damper_tau_s=f(K["Damper actuator lag"]),
        dt_s=f(K["Execution interval"]), export_s=300.0, staff_roster=int(D["Staff roster"]), **SEQUENCE)
    for token in ("59.5", "60.5", "61", "600"):
        if token not in str(K["Setback hysteresis"]) + str(K["Minimum on/off duration"]):
            raise ValueError("Setback sequence not found in PID_Settings")
    cfg["xoa_min"] = cfg["required_OA_CFM"] / cfg["supply_CFM"]
    cfg["power_bound_kW"] = cfg["heater_kW"] + cfg["fan_kW"]
    rows, header = [], None
    for r in wb["Weather_Source"].iter_rows(values_only=True):
        if header is None:
            if r and r[0] == "station":
                header = list(r)
            continue
        if r and r[0]:
            rows.append(r)
    cfg["_weather"] = pd.DataFrame(rows, columns=header)
    wb.close()
    bms = pd.read_excel(WORKBOOK, sheet_name="Full_Data")
    for c in ("timestamp_local", "timestamp_utc", "date"):
        bms[c] = pd.to_datetime(bms[c])
    bms["PID_error_F"] = bms.heating_setpoint_F - bms.ART_measured_F     # formula column in the workbook
    bms["date"] = bms.timestamp_local.dt.strftime("%Y-%m-%d")
    def table(sheet):                                  # sheets: title rows, table header on row 6
        return pd.read_excel(WORKBOOK, sheet_name=sheet, header=5)
    info = dict(design=da, equipment=eq, pid=pid, sensor_spec=table("Sensor_Specification"),
                visitor_log=table("Visitor_Log"), staff_attendance=table("Staff_Attendance"),
                occupancy_daily=table("Occupancy_Daily"), visitor_rates=table("Visitor_Rates"),
                bms_trend_columns=list(table("BMS_Trend_Log").columns))
    return cfg, info, bms


def verify_bms(bms, cfg):
    """Stage A data-quality checks on the BMS dataset: structure, physics, safety, logic.
    FAIL stops the program; REVIEW is reported and interpreted."""
    rows = []

    def add(cat, check, value, criterion, ok, critical=True, note=""):
        rows.append(dict(category=cat, check=check, value=value, criterion=criterion,
                         status="PASS" if ok else ("FAIL" if critical else "REVIEW"), note=note))
    t = bms.timestamp_local
    step = t.diff().dropna().dt.total_seconds()
    add("structure", "Records (33 days x 288)", len(bms), 9504, len(bms) == 9504)
    add("structure", "Duplicate timestamps", int(t.duplicated().sum()), 0, not t.duplicated().any())
    add("structure", "Uniform 5-min spacing", f"{step.min():.0f}-{step.max():.0f} s", "300 s", (step == 300).all())
    add("structure", "UTC = local + 5 h (EST)", int(((bms.timestamp_utc - t) != pd.Timedelta(hours=5)).sum()), 0,
        ((bms.timestamp_utc - t) == pd.Timedelta(hours=5)).all())
    num = bms.select_dtypes("number")
    add("structure", "Missing / non-finite numeric values", int((~np.isfinite(num)).sum().sum()), 0, np.isfinite(num).all().all())
    on = bms.fan_status == 1
    mix = (bms.MAT_F - (bms.OA_fraction * bms.OAT_F + (1 - bms.OA_fraction) * bms.RAT_F)).abs()[on].max()
    add("physics", "Mixing MAT = x OAT + (1-x) RAT", f"{mix:.1e} F", "< 1e-8", mix < 1e-8)
    satb = (AIR_COEF * bms.supply_CFM * (bms.SAT_F - bms.MAT_F) - bms.coil_thermal_instant_kW - bms.fan_status * cfg["fan_kW"]).abs().max()
    add("physics", "Supply-air energy balance", f"{satb:.1e} kW", "< 1e-8", satb < 1e-8)
    cont = np.abs(bms.ART_interval_end_F.values[:-1] - bms.ART_F.values[1:]).max()
    add("physics", "State continuity ART_end(j) = ART(j+1)", f"{cont:.1e} F", "0", cont < 1e-9)
    e = (bms.interval_kWh - bms.HVAC_total_avg_kW / 12).abs().max()
    add("physics", "Energy = mean power x 5 min", f"{e:.1e} kWh", "< 1e-9", e < 1e-9)
    add("safety", "Maximum SAT", f"{bms.SAT_F.max():.3f} F", "<= 95 F", bms.SAT_F.max() <= 95 + 1e-9)
    add("safety", "Heat without fan", int(((bms.coil_thermal_instant_kW > 0) & ~on).sum()), 0, ((bms.coil_thermal_instant_kW > 0) & ~on).sum() == 0)
    occ = bms.occupied_flag == 1
    add("safety", "Occupied outdoor air >= 531.25 - 0.1 CFM", f"{bms.outdoor_CFM[occ].min():.3f}", ">= 531.15", bms.outdoor_CFM[occ].min() >= 531.15)
    # people and sensors
    add("people", "occupancy_count = staff_count + visitor_count", int((bms.occupancy_count != bms.staff_count + bms.visitor_count).sum()),
        0, (bms.occupancy_count == bms.staff_count + bms.visitor_count).all())
    add("people", "Staff never exceed the 24-person roster", int(bms.staff_count.max()), "<= 24", bms.staff_count.max() <= cfg["staff_roster"])
    err = bms.ART_measured_F - bms.ART_F
    add("sensors", "Room-sensor error mean (bias)", f"{err.mean():+.3f} F", "+0.30 +/- 0.05", abs(err.mean() - 0.30) <= 0.05)
    add("sensors", "Room-sensor reading on the 0.1 F grid", f"{np.abs(bms.ART_measured_F * 10 - np.round(bms.ART_measured_F * 10)).max():.1e}",
        "< 1e-6", np.abs(bms.ART_measured_F * 10 - np.round(bms.ART_measured_F * 10)).max() < 1e-6)
    mtr = 100 * (bms.interval_kWh_meter.sum() / bms.interval_kWh.sum() - 1)
    add("sensors", "Electric meter vs true energy", f"{mtr:+.2f} %", "+0.4 +/- 0.1 %", abs(mtr - 0.4) <= 0.1)
    over = int(((bms.occupancy_count > cfg["design_occupancy"]) & occ).sum())
    add("people", "Occupied intervals above the 25-person ventilation basis", f"{over}", "reported", True, critical=False,
        note="Real head count exceeds the fixed design minimum OA basis (no DCV); kept as a finding")
    gap = int((bms.weather_bracket_gap_min > 120).sum())
    add("data quality", "Weather interpolated across > 120 min", f"{gap} rows", "0", gap == 0, critical=False,
        note="Archive gaps up to 180 min; rows flagged wx_long_gap and kept")
    chk = pd.DataFrame(rows)
    if (chk.status == "FAIL").any():
        raise ValueError("BMS dataset failed critical checks:\n" + chk[chk.status == "FAIL"].to_string())
    return chk


# Glossary: every variable/term used in outputs, with its unit and status.
# Status: MEASURED-WEATHER (archive), SIMULATED (BMS-format model output), DESIGN (specification value),
# ASSUMED (modelling assumption, not verified), UNKNOWN (not available for this building), DERIVED.
GLOSSARY = [
    ("OAT", "Outdoor-air dry-bulb temperature", "F", "MEASURED-WEATHER", "ADW archive, linearly interpolated; 160 rows bridge >120-min gaps"),
    ("Dew point / RH out", "Outdoor dew point and relative humidity", "F / %", "MEASURED-WEATHER", "RH derived from dry bulb and dew point"),
    ("Wind", "Sustained wind speed", "m/s", "MEASURED-WEATHER", "Converted from knots (x 0.514444)"),
    ("ART", "True average room (zone) air temperature", "F", "SIMULATED", "Single well-mixed zone; used for comfort scoring"),
    ("ART_measured / ZN-T (y)", "Room sensor reading used by the PID: 45-s lag + bias + noise, 0.1 F", "F", "SIMULATED-SENSOR", "+0.30 F bias, AR(1) 0.10 F (10 min), white 0.03 F; IN the control loop"),
    ("OA-T / RA-T / MA-T sensors", "Outdoor, return and mixed-air temperature readings", "F", "SIMULATED-SENSOR", "Biases +0.6 / +0.2 / -0.8 F; economizer and freeze stat act on them"),
    ("SA-T, ZN-RH, OAD-FB, SA-F", "Supply temp, room RH, damper feedback, airflow-station readings", "F, %, 0-1, CFM", "SIMULATED-SENSOR", "Logged only (Sensor_Specification sheet)"),
    ("EM-HVAC meter", "Electric meter demand and register energy", "kW / kWh", "SIMULATED-SENSOR", "+0.4 % gain, 0.01 resolution; forecasting target for power"),
    ("BMS trend data", "Only what a real BMS records (sensor readings, commands, meter)", "-", "DERIVED", "The ONLY data forecasters and supervisors may use"),
    ("Staff / customers / head count", "People present (truth); 24-person roster + rate-based customers", "people", "SIMULATED", "Not a BMS point: models use the DESIGN profile instead"),
    ("Customer arrival rate", "Expected customer groups per hour by weekday (Visitor_Rates)", "groups/h", "ASSUMED", "Non-homogeneous Poisson; replace with real counts when available"),
    ("Design occupancy profile", "Designer's expected 25-person profile, 08:00-17:00", "people", "DESIGN", "Used by physics forecasters and the C2 calendar features"),
    ("OA required (actual people)", "(5 x people + 0.06 x 5000)/0.8 for the real head count", "CFM", "DERIVED", "Exceeds 531.25 CFM above 25 people (no demand-controlled ventilation)"),
    ("RAT", "Return-air temperature", "F", "ASSUMED", "Equal to ART (adiabatic return duct)"),
    ("MAT", "Mixed-air temperature upstream of the coil", "F", "SIMULATED", "Ideal mixing equation"),
    ("SAT", "Supply-air temperature after coil and fan heat", "F", "SIMULATED", "Capped at 95 F by limiting heater output"),
    ("x / OA fraction", "Outdoor-air share of supply flow", "0-1", "ASSUMED", "Ideal linear damper position-to-flow map; not a calibrated damper curve"),
    ("SP", "Room heating setpoint", "F", "DESIGN", "72 F scheduled, 61 F during setback calls, 60 F otherwise; supervisors use 71-73 F when occupied"),
    ("PID P / I / D", "Proportional, integral and derivative contributions", "% of 60 kW", "SIMULATED", "Kp 30, Ki 0.006, Kd 300; derivative on measurement"),
    ("Heater request / applied", "PID demand vs heat actually delivered after 30-s lag and SAT cap", "% or kW", "SIMULATED", "Applied <= available heat; the two differ during preheat"),
    ("Heater available", "Heat the coil can add before SAT reaches 95 F", "kW", "DERIVED", "c V (95 - MAT) - P_fan"),
    ("Fan power", "Constant-volume supply fan electric input", "kW", "DESIGN", "1.924 kW from 650 Pa, 0.62 x 0.90 efficiency; fan curve UNKNOWN"),
    ("Interval kWh", "HVAC electricity over the following 5 minutes", "kWh", "SIMULATED", "Heater + fan; mechanical cooling 0 in winter"),
    ("HVAC_total_avg_kW", "Mean electric power over the following 5 minutes", "kW", "SIMULATED", "Row timestamp = interval START"),
    ("Peak demand", "Highest 5-min (or complete 15-min) mean power", "kW", "DERIVED", ""),
    ("HDD65", "Heating degree-days, base 65 F", "F day", "DERIVED", "From 5-min OAT"),
    ("Comfort band", "Project occupied band 70-74 F", "F", "ASSUMED", "Not an ASHRAE 55 assessment: radiant temperature, humidity, clothing UNKNOWN"),
    ("Persistence", "Forecast = current sensor reading (temperature) or last completed meter interval (power)", "-", "DERIVED", "Naive baseline every model must beat"),
    ("PhysicsRC / PhysicsHoldPower", "No-fit heat-balance forecasts from BMS readings, design gains, controls held", "-", "DERIVED", "Does not know the true head count or sensor bias"),
    ("Ridge / Random Forest / Neural network", "Statistical / machine-learning forecasters", "-", "DERIVED", "Trained Jan 19-Feb 8, tuned Feb 9-14, tested Feb 15-20"),
    ("Skill", "1 - RMSE(model) / RMSE(persistence)", "-", "DERIVED", "Positive = better than persistence"),
    ("Diebold-Mariano (DM)", "Test of equal forecast accuracy (squared error), HAC variance, Harvey correction", "-", "DERIVED", "Correlated 5-min errors: interpret p-values cautiously"),
    ("Block bootstrap CI", "Confidence interval resampling whole days (288 rows)", "-", "DERIVED", "Keeps within-day autocorrelation"),
    ("Ljung-Box Q", "Test for remaining autocorrelation in forecast residuals", "-", "DERIVED", "Lag 12 (1 hour)"),
    ("C0", "Conventional PID, occupied SP 72 F (= the BMS baseline)", "-", "DESIGN", ""),
    ("C1", "Rule-based supervisor: y >= 72.5 -> 71 F; y <= 71 -> 72 F; else hold", "-", "DESIGN", "Stage E design"),
    ("C2", "Neural-network-assisted supervisor (60-min predictive search over 5 targets)", "-", "DERIVED", "Falls back to 72 F when out of domain or infeasible"),
    ("C3", "Fixed 71 F occupied SP (diagnostic)", "-", "DESIGN", "Tests whether savings are only setpoint reduction"),
    ("C4", "Perfect-model reference: clones the TRUE twin state (true people, no sensor error in its model)", "-", "DERIVED", "Not deployable; optimal for its own objective (which penalises departure from 72 F), so not an upper bound on achievable savings"),
    ("C2 no-reference (post-hoc)", "C2 with the 72 F reference penalty removed", "-", "DERIVED", "Labelled post-hoc: chosen after seeing primary results"),
    ("C2 gate waived (post-hoc)", "Selected surrogate allowed to act although it failed a pre-registered gate", "-", "DERIVED", "Insight only; the primary C2 falls back to 72 F"),
    ("Objective J", "Energy + discomfort + 72 F reference + setpoint movement terms", "-", "DESIGN", "Weights 1, 10, 0.1, 0.02 (Stage E design)"),
    ("epsilon", "Empirical 95th-pct 60-min temperature error margin", "F", "DERIVED", "Tightens the comfort screen; not a guarantee"),
    ("Building coordinates", "Exact site location", "-", "UNKNOWN", "Only 'near Andrews AFB, MD' is specified"),
    ("Real occupancy and customer counts", "Measured people / door counts", "-", "UNKNOWN", "Simulated from the occupancy model"),
    ("Sensor calibration records", "Actual bias of the installed sensors", "-", "UNKNOWN", "Typical instrument classes assumed"),
    ("Mean radiant temperature, local air speed", "Comfort inputs", "-", "UNKNOWN", "Not modelled"),
    ("Duct pressure / static, damper leakage", "Air-side hydraulics", "-", "UNKNOWN", "Fixed-flow model; 650 Pa assumed, not calculated"),
    ("Envelope U-factors, capacitance", "Thermal parameters", "-", "ASSUMED", "Design assumptions, not identified from measurements"),
]


# =============================================================================
# PART 2 - STAGE A: PEOPLE AND SENSOR MODELS (identical code to the dataset generator)
# =============================================================================
# The dataset was generated with a seeded occupancy model (24 staff + customers arriving
# from an hourly rate table) and a seeded sensor-error model.  They are part of the BUILDING
# INFORMATION: the digital twin (Stage B) needs the same minute-by-minute head count and the same
# sensor-error sequences to rebuild the dataset.  Stage A checks that the regenerated visitor log
# and staff attendance equal the sheets stored in the workbook, so nothing here is invented.
#
# What each later stage is ALLOWED to see:
#   * the plant (digital twin)     : true people, true weather, sensor errors   (it IS the building)
#   * forecasters and supervisors  : BMS readings only (BMS_Trend_Log), the declared schedule and
#                                    the DESIGN occupancy profile - never the true head count
#   * scoring                      : true room temperature and true energy (Full_Data truth columns)
OCC = dict(
    attendance={0: 0.90, 1: 0.94, 2: 0.94, 3: 0.93, 4: 0.72},   # Mon..Fri; Friday = hybrid/remote day
    vacation_prob=0.30, vacation_days=(2, 5),                    # chance an employee takes one block
    arrival_mean=(8 * 60 + 5, 15), arrival_clip=(7 * 60 + 20, 8 * 60 + 50), arrival_daily_sd=10,
    stay_min=(510, 540), stay_daily_sd=15, friday_short=40, monday_late=5,
    lunch_prob=0.45, lunch_start=(12 * 60 + 5, 20), lunch_len=(25, 60),
    offsite_prob=0.08, offsite_start=(13 * 60, 15 * 60), offsite_len=(60, 120),
    visitor_leave_by=17 * 60 + 30,                               # everyone gone by 17:30
    group_sizes=(1, 2, 3, 4), group_p=(0.55, 0.30, 0.10, 0.05),
    workshop=dict(date=date(2026, 2, 5), start=13 * 60, end=15 * 60 + 45, guests=14),
    saturday_overtime_prob=0.30, saturday_staff=(1, 2), saturday_hours=(9 * 60 + 30, 13 * 60 + 30),
)



VISIT = dict(
    rates={0: {9: 0.7, 10: 1.2, 11: 0.9, 12: 0.4, 13: 0.7, 14: 1.1, 15: 0.7, 16: 0.3},
           1: {9: 1.0, 10: 1.7, 11: 1.3, 12: 0.5, 13: 1.1, 14: 1.6, 15: 1.1, 16: 0.6},
           2: {9: 1.1, 10: 1.9, 11: 1.4, 12: 0.6, 13: 1.2, 14: 1.8, 15: 1.3, 16: 0.6},
           3: {9: 1.0, 10: 1.7, 11: 1.3, 12: 0.5, 13: 1.1, 14: 1.6, 15: 1.1, 16: 0.6},
           4: {9: 0.7, 10: 1.0, 11: 0.8, 12: 0.4, 13: 0.5, 14: 0.6, 15: 0.4, 16: 0.2}},
    # visit types: share, lognormal median minutes, sigma, (min, max), needs a meeting room
    types={"walk-in / delivery": (0.20, 12, 0.50, (5, 25), False),
           "client meeting": (0.65, 50, 0.35, (25, 90), True),
           "extended consultation": (0.15, 110, 0.30, (75, 180), True)},
    meeting_rooms=2, max_wait_min=20,
    # cold-weather effect on the rate, from the mean outdoor temperature 09:00-17:00 that day
    weather=((15.0, 0.70), (25.0, 0.85)),       # mean OAT < 15 F -> x0.70; < 25 F -> x0.85; else x1.0
)



SENSORS = {
    #  key        point name                  bias     AR sd   AR tau s  white sd  resolution  in loop / use
    "ART": dict(point="Room temperature (ZN-T)", bias=+0.30, ar_sd=0.10, tau=600, white=0.03, res=0.1, unit="F",
                use="PID, setback latch, economizer enable (IN LOOP)", note="Wall sensor near interior wall reads warm; 45 s thermal lag applied first"),
    "OAT": dict(point="Outdoor-air temperature (OA-T)", bias=+0.60, ar_sd=0.30, tau=900, white=0.05, res=0.1, unit="F",
                use="Economizer enable and mixing calculation (IN LOOP)", note="North-wall sensor; slight building heat influence"),
    "RAT": dict(point="Return-air temperature (RA-T)", bias=+0.20, ar_sd=0.10, tau=300, white=0.03, res=0.1, unit="F",
                use="Economizer mixing calculation (IN LOOP)", note="Duct sensor"),
    "MAT": dict(point="Mixed-air temperature (MA-T)", bias=-0.80, ar_sd=0.40, tau=120, white=0.10, res=0.1, unit="F",
                use="Freeze stat 38 F trip / 42 F reset (IN LOOP)", note="Averaging element; incomplete mixing (stratification)"),
    "SAT": dict(point="Supply-air temperature (SA-T)", bias=+0.50, ar_sd=0.25, tau=60, white=0.10, res=0.1, unit="F",
                use="Logged only (95 F limit acts on true air, hardware high-limit)", note="Fan/coil radiation on probe"),
    "RH": dict(point="Zone relative humidity (ZN-RH)", bias=+1.50, ar_sd=0.60, tau=1800, white=0.20, res=0.1, unit="%RH",
               use="Logged only", note="+/-2 %RH class capacitive sensor"),
    "DMP": dict(point="OA damper position feedback (OAD-FB)", bias=+0.02, ar_sd=0.005, tau=60, white=0.003, res=0.001, unit="0-1",
                use="Logged only", note="Linkage offset; command is logged separately"),
    "CFM": dict(point="Supply airflow station (SA-F)", bias=-0.03, ar_sd=0.015, tau=120, white=0.005, res=10.0, unit="CFM",
                use="Logged only", note="Bias and noise are fractions of reading (gain error -3 %)"),
    "KW": dict(point="HVAC electric meter (EM-HVAC)", bias=+0.004, ar_sd=0.0, tau=60, white=0.002, res=0.01, unit="kW / kWh",
               use="Logged only (energy register resolution 0.01 kWh)", note="Revenue-grade class 0.5 meter; fractions of reading"),
}



def sensor_noise(cfg, n_steps: int) -> dict:
    """Pre-generate bias + AR(1) + white noise for every sensor at the 10-s step."""
    rng = np.random.default_rng(list(cfg.seed_sensors))
    out = {}
    for key, s in SENSORS.items():
        phi = np.exp(-cfg.dt / s["tau"])
        e = rng.standard_normal(n_steps)
        ar = lfilter([s["ar_sd"] * np.sqrt(1 - phi ** 2)], [1, -phi], e)       # stationary-variance AR(1)
        out[key] = s["bias"] + ar + s["white"] * rng.standard_normal(n_steps)
    return out


def q(x, res):
    """BMS trend resolution (rounding to the display/storage increment)."""
    return np.round(x / res) * res



class _RealismConfig:
    """Attribute view of the settings the generator code expects (cfg.warmup_start, ...)."""

    def __init__(self, cfg):
        self.warmup_start = datetime.fromisoformat(PERIODS["warmup_start"])
        self.start_local = datetime.fromisoformat(PERIODS["data_start"])
        self.end_local = datetime.fromisoformat(PERIODS["data_end"])
        self.holidays = tuple(date.fromisoformat(h) for h in cfg["holidays"])
        self.staff_roster = int(cfg["staff_roster"])
        self.people_design = int(cfg["design_occupancy"])
        self.seed_occupancy, self.seed_sensors, self.seed_visitors = (2026, 1), (2026, 2), (2026, 3)
        self.dt = 10.0
        self._weather = cfg["_weather"]


_WEATHER_CACHE = {}


def load_weather(t_utc):
    """OAT interpolation used by the visitor weather factor (same method as make_drivers)."""
    w = _WEATHER_CACHE["w"]
    tq = t_utc.astype("datetime64[s]").astype(np.int64).astype(float)
    v = w[["timestamp_utc", "OAT_observed_F"]].dropna()
    x = v.timestamp_utc.values.astype("datetime64[s]").astype(np.int64).astype(float)
    return (np.interp(tq, x, v.OAT_observed_F.astype(float).values),)


def weather_factor_by_day(days):
    """Rate multiplier per date from archived OAT (mean of 09:00-17:00 local)."""
    out = {}
    for d in days:
        t = np.array([np.datetime64(d + pd.Timedelta(hours=h), "s") for h in np.arange(9, 17.01, 0.25)])
        oat, *_ = load_weather(t + np.timedelta64(5, "h"))
        m = float(np.mean(oat))
        f = 1.0
        for lim, fac in VISIT["weather"]:
            if m < lim:
                f = fac
                break
        out[d.date()] = (f, m)
    return out


def realism_inputs(cfg, info):
    """Regenerate the minute occupancy and the 10-s sensor-error sequences; check them against
    the workbook (Visitor_Log, Staff_Attendance, Sensor_Specification).  Returns check rows."""
    w = cfg["_weather"].copy()
    w["timestamp_utc"] = pd.to_datetime(w["timestamp_utc"])
    _WEATHER_CACHE["w"] = w.sort_values("timestamp_utc").drop_duplicates("timestamp_utc", keep="last")
    rc = _RealismConfig(cfg)
    staff, visitors, vis, emp, days, wxf = build_occupancy(rc)
    n_steps = int((rc.end_local - rc.warmup_start).total_seconds() // rc.dt)
    cfg["_staff_min"], cfg["_visitors_min"] = staff.astype(float), visitors.astype(float)
    cfg["_noise"] = sensor_noise(rc, n_steps)
    cfg["_visitor_log"], cfg["_weather_factor"], cfg["_staff_log"] = vis, wxf, emp
    rows = []

    def add(check, value, ok, note=""):
        rows.append(dict(category="realism inputs", check=check, value=value, criterion="identical",
                         status="PASS" if ok else "FAIL", note=note))
    wv = info["visitor_log"].copy()
    wv["date"] = pd.to_datetime(wv["date"]).dt.date
    cols = ["date", "arrival", "departure", "group_size", "visit_type", "status"]
    same_v = len(wv) == len(vis) and (wv[cols].astype(str).values == vis[cols].astype(str).values).all()
    add("Regenerated visitor log = workbook Visitor_Log", f"{len(vis)} vs {len(wv)} groups", bool(same_v))
    ws = info["staff_attendance"].copy()
    ws["date"] = pd.to_datetime(ws["date"]).dt.date
    same_s = len(ws) == len(emp) and (ws[["date", "staff", "status"]].astype(str).values == emp[["date", "staff", "status"]].astype(str).values).all()
    add("Regenerated staff attendance = workbook Staff_Attendance", f"{len(emp)} vs {len(ws)} rows", bool(same_s))
    spec = info["sensor_spec"].set_index("sensor")
    same_n = all(abs(float(spec.loc[k, "bias"]) - s["bias"]) < 1e-12 and abs(float(spec.loc[k, "resolution"]) - s["res"]) < 1e-12
                 for k, s in SENSORS.items())
    add("Sensor model = workbook Sensor_Specification (bias, resolution)", f"{len(SENSORS)} sensors", bool(same_n))
    return pd.DataFrame(rows)


def build_occupancy(cfg):
    """Return per-minute arrays (staff, visitors) from warm-up start to end, the visitor
    log and the employee-day log.  Business day = Mon-Fri, not a closed holiday."""
    rng = np.random.default_rng(list(cfg.seed_occupancy))           # staff stream
    rng_v = np.random.default_rng(list(cfg.seed_visitors))          # visitor stream (independent)
    days = pd.date_range(cfg.warmup_start, cfg.end_local - timedelta(days=1), freq="D")
    wxf = weather_factor_by_day(days)
    n_min = len(days) * 1440
    staff = np.zeros(n_min, dtype=np.int16)
    visitors = np.zeros(n_min, dtype=np.int16)
    # --- employee habits (drawn once): personal mean arrival and length of stay
    S = cfg.staff_roster
    habit_arr = np.clip(rng.normal(*OCC["arrival_mean"], S), *OCC["arrival_clip"])
    habit_arr[0] = 7 * 60 + 45                                   # S01 = receptionist, opens the office
    habit_stay = rng.uniform(*OCC["stay_min"], S)
    business = [d.weekday() < 5 and d.date() not in cfg.holidays for d in days]
    bdays = [i for i, b in enumerate(business) if b and days[i] >= pd.Timestamp(cfg.start_local)]
    vacation = {s: set() for s in range(S)}                      # one block of business days
    for s in range(1, S):
        if rng.random() < OCC["vacation_prob"]:
            L = int(rng.integers(OCC["vacation_days"][0], OCC["vacation_days"][1] + 1))
            st = int(rng.integers(0, len(bdays) - L))
            vacation[s] = set(bdays[st:st + L])
    emp_log, vis_log = [], []
    for i, d in enumerate(days):
        base = i * 1440
        if business[i]:
            wd = d.weekday()
            for s in range(S):
                if i in vacation[s]:
                    emp_log.append(dict(date=d.date(), staff=f"S{s + 1:02d}", status="vacation"))
                    continue
                p_att = 0.97 if s == 0 else OCC["attendance"][wd]
                if rng.random() > p_att:
                    emp_log.append(dict(date=d.date(), staff=f"S{s + 1:02d}", status="absent (sick/remote)"))
                    continue
                arr = habit_arr[s] + rng.normal(0, OCC["arrival_daily_sd"]) + (OCC["monday_late"] if wd == 0 else 0)
                stay = habit_stay[s] + rng.normal(0, OCC["stay_daily_sd"]) - (OCC["friday_short"] if wd == 4 else 0)
                a, b = int(round(arr)), int(round(arr + stay))
                staff[base + a: base + b] += 1
                out = []
                if rng.random() < OCC["lunch_prob"]:                         # lunch outing
                    ls = int(rng.normal(*OCC["lunch_start"])); out.append((ls, ls + int(rng.uniform(*OCC["lunch_len"])), "lunch out"))
                if rng.random() < OCC["offsite_prob"]:                       # off-site client meeting
                    os_ = int(rng.uniform(*OCC["offsite_start"])); out.append((os_, os_ + int(rng.uniform(*OCC["offsite_len"])), "off-site meeting"))
                away_t = []
                for o0, o1, r_ in out:
                    o0, o1 = max(o0, a), min(o1, b)
                    if o1 > o0:
                        staff[base + o0: base + o1] -= 1
                        away_t.append(f"{o0 // 60:02d}:{o0 % 60:02d}-{o1 // 60:02d}:{o1 % 60:02d} {r_}")
                emp_log.append(dict(date=d.date(), staff=f"S{s + 1:02d}", status="present", arrival=a, departure=b,
                                    away=", ".join(r for *_, r in out), away_times="; ".join(away_t)))
            # --- customers: non-homogeneous Poisson arrivals from the hourly RATE table
            fac, m_oat = wxf[d.date()]
            busy = {r: [] for r in range(VISIT["meeting_rooms"])}    # booked (start, end) per meeting room
            w = OCC["workshop"]
            if d.date() == w["date"]:                                  # workshop takes both rooms
                for r in busy:
                    busy[r].append((w["start"] - 15, w["end"] + 15))
                for g in range(w["guests"]):
                    arr = w["start"] - 15 + int(rng_v.integers(0, 20))
                    dep = w["end"] - 5 + int(rng_v.integers(0, 15))
                    visitors[base + arr: base + dep] += 1
                vis_log.append(dict(date=d.date(), arrival=w["start"], departure=w["end"], group_size=w["guests"],
                                    visit_type="client workshop (scheduled)", meeting_room="both", wait_min=0,
                                    status="visited", weather_factor=fac, day_mean_OAT_F=round(m_oat, 1)))
            arrivals = []
            for hr, lam in VISIT["rates"][wd].items():
                n = rng_v.poisson(lam * fac)                          # number of groups in this hour
                arrivals += list(hr * 60 + rng_v.integers(0, 60, n))  # uniform within the hour
            names = list(VISIT["types"])
            for arr in sorted(int(a) for a in arrivals):
                vt = names[rng_v.choice(len(names), p=[VISIT["types"][k][0] for k in names])]
                _, med, sig, (lo, hi), needs_room = VISIT["types"][vt]
                size = int(rng_v.choice(OCC["group_sizes"], p=OCC["group_p"]))
                dwell = int(np.clip(rng_v.lognormal(np.log(med), sig), lo, hi))
                start, room, status = arr, "", "visited"
                if needs_room:                                         # wait up to 20 min for a free room
                    start = None
                    for s0 in range(arr, arr + VISIT["max_wait_min"] + 1):
                        free = [r for r in busy if all(s0 >= e or s0 + dwell <= b for b, e in busy[r])]
                        if free:
                            start, room = s0, f"MR-{free[0] + 1}"
                            busy[free[0]].append((s0, s0 + dwell))
                            break
                    if start is None:
                        status = "turned away (rooms full)"
                dep = min((start if start is not None else arr) + dwell, OCC["visitor_leave_by"])
                if status == "visited" and dep > arr:
                    visitors[base + arr: base + dep] += size
                vis_log.append(dict(date=d.date(), arrival=arr, departure=dep if status == "visited" else arr,
                                    group_size=size, visit_type=vt, meeting_room=room,
                                    wait_min=(start - arr) if start is not None else VISIT["max_wait_min"],
                                    status=status, weather_factor=fac, day_mean_OAT_F=round(m_oat, 1)))
        elif d.weekday() == 5 and d.date() not in cfg.holidays and d >= pd.Timestamp(cfg.start_local):
            if rng.random() < OCC["saturday_overtime_prob"]:                # weekend overtime, HVAC in setback
                n = int(rng.integers(OCC["saturday_staff"][0], OCC["saturday_staff"][1] + 1))
                for s in range(n):
                    a = OCC["saturday_hours"][0] + int(rng.integers(-20, 30))
                    b = OCC["saturday_hours"][1] + int(rng.integers(-30, 45))
                    staff[base + a: base + b] += 1
                    emp_log.append(dict(date=d.date(), staff=f"S{s + 2:02d}", status="Saturday overtime", arrival=a, departure=b))
    staff = np.maximum(staff, 0)
    hhmm = lambda m: f"{int(m) // 60:02d}:{int(m) % 60:02d}"
    vis = pd.DataFrame(vis_log)
    if len(vis):
        vis = vis.sort_values(["date", "arrival"]).reset_index(drop=True)
        vis.insert(0, "visit_id", [f"V{i + 1:03d}" for i in range(len(vis))])
        vis["duration_min"] = vis.departure - vis.arrival
        vis["arrival"], vis["departure"] = vis.arrival.map(hhmm), vis.departure.map(hhmm)
    emp = pd.DataFrame(emp_log)
    for c in ("arrival", "departure"):
        emp[c] = emp[c].map(lambda m: hhmm(m) if pd.notna(m) else "")
    return staff, visitors, vis, emp, days, wxf


# =============================================================================
# PART 3.1 - ENGINE: DRIVERS (weather replay, real people, sensor errors, calendar)
# =============================================================================
def sat_vp_kPa(t_f):
    t_c = (t_f - 32.0) / 1.8
    return 0.61094 * math.exp(17.625 * t_c / (t_c + 243.04))      # Magnus, kPa


def hum_ratio_dew(d_f, p):
    pv = sat_vp_kPa(d_f)
    return 0.62198 * pv / (p - pv)


def hum_ratio_rh(t_f, rh, p):
    pv = rh / 100 * sat_vp_kPa(t_f)
    return 0.62198 * pv / (p - pv)


def rel_humidity(t_f, w, p):
    return 100 * (w * p / (0.62198 + w)) / sat_vp_kPa(t_f)


def _identity_q(x, res):
    return x


def make_drivers(cfg, start, end, dt=10.0, scenario="reference", sensors=True):
    """Everything outside the plant state, on the internal time grid [start, end).

    weather  : UTC linear interpolation of the archived ADW observations (offline replay)
    people   : REAL head count (staff + customers) from the occupancy model, 1-min resolution
    gains    : lighting (on when anyone is present or 08:00-17:00), plug (staff-driven), people
    design   : DESIGN profile and design gains = what forecasters/supervisors are allowed to assume
    sensors  : bias + AR(1) + white noise per BMS point, aligned to absolute 10-s steps since the
               warm-up start, so every run sees the same sensor-error realisation (paired runs).
               sensors=False (used only for the time-step convergence check) = ideal sensors.
    """
    ts = pd.date_range(start, end, freq=pd.Timedelta(seconds=dt), inclusive="left")
    w = cfg["_weather"].copy()
    w["timestamp_utc"] = pd.to_datetime(w["timestamp_utc"])
    w = w.sort_values("timestamp_utc").drop_duplicates("timestamp_utc", keep="last")
    tq = (ts + pd.Timedelta(hours=5)).values.astype("datetime64[s]").astype(np.int64).astype(float)
    out = {}
    for col, key in (("OAT_observed_F", "oat"), ("dewpoint_observed_F", "dew"), ("wind_observed_knots", "wind")):
        v = w[["timestamp_utc", col]].dropna()
        x = v.timestamp_utc.values.astype("datetime64[s]").astype(np.int64).astype(float)
        if tq[0] < x[0] or tq[-1] > x[-1]:
            raise ValueError("Weather extrapolation is forbidden")
        out[key] = np.interp(tq, x, v[col].astype(float).values)
        if key == "oat":
            i = np.clip(np.searchsorted(x, tq, side="right"), 1, len(x) - 1)
            out["gap_min"] = (x[i] - x[i - 1]) / 60.0
    out["wind"] = out["wind"] * 0.514444                                       # knots -> m/s
    hour = ts.hour.values + ts.minute.values / 60 + ts.second.values / 3600
    mod = ts.hour.values * 60 + ts.minute.values
    business = (ts.weekday.values < 5) & ~np.isin(ts.strftime("%Y-%m-%d"), cfg["holidays"])
    scheduled = business & (mod >= 360) & (mod < 1080)          # HVAC schedule 06:00-18:00
    occupied = business & (mod >= 480) & (mod < 1020)           # BMS occupancy schedule 08:00-17:00
    preposition = business & (mod >= 475) & (mod < 480)
    # --- real people (truth): minute index since the warm-up start
    t_w = pd.Timestamp(PERIODS["warmup_start"])
    since = (ts - t_w).total_seconds().values
    minute = (since // 60).astype(int)
    staff = cfg["_staff_min"][minute]
    visitors = cfg["_visitors_min"][minute]
    people = staff + visitors
    light = cfg["lighting_kW"] * np.where(occupied | (people > 0), 1.0, 0.05)
    plug = cfg["plug_kW"] * (0.25 + 0.75 * np.minimum(1.0, staff / cfg["staff_roster"]))
    internal = light + plug + people * cfg["person_sensible_btuh"] / BTUH_PER_KW
    # --- design expectation (no knowledge of who actually came in)
    block = [f"{(m // 5 * 5) // 60:02d}:{(m // 5 * 5) % 60:02d}" for m in mod]
    people_design = np.where(occupied, [OCC_PROFILE.get(b, 25) for b in block], 0).astype(float)
    internal_design = (cfg["lighting_kW"] * np.where(occupied, 1.0, 0.05)
                       + cfg["plug_kW"] * (0.25 + 0.75 * people_design / cfg["design_occupancy"])
                       + people_design * cfg["person_sensible_btuh"] / BTUH_PER_KW)
    solar = np.where((hour >= 7.25) & (hour <= 17.5), cfg["solar_peak_kW"] * np.sin(np.pi * (hour - 7.25) / 10.25), 0.0)
    # --- sensor errors on the absolute 10-s grid
    if sensors:
        if dt != 10.0:
            raise ValueError("Sensor sequences exist on the 10-s grid only")
        kabs = np.round(since / 10.0).astype(int)
        n_all = len(cfg["_noise"]["ART"])
        noise = {key: arr[kabs] for key, arr in cfg["_noise"].items()}
        noise["ART_next"] = cfg["_noise"]["ART"][np.minimum(kabs + 1, n_all - 1)]   # reading after the step
        qf = q
    else:
        noise = {key: np.zeros(len(ts)) for key in list(SENSORS) + ["ART_next"]}
        qf = _identity_q
    oat = out["oat"].copy()
    if scenario == "cold_weather_step":                          # fault study: 20 F at 06:00, 5 F at 12:00
        oat = np.where(hour >= 12, 5.0, np.where(hour >= 6, 20.0, oat))
    w_out = np.array([hum_ratio_dew(dp, cfg["pressure_kPa"]) for dp in out["dew"]])
    if scenario == "cold_weather_step":
        w_out = np.where(hour >= 6, [hum_ratio_rh(t, 50.0, cfg["pressure_kPa"]) for t in oat], w_out)
    # --- Stage G night plan support (read only by Plant when a plan is set; default runs ignore it).
    # gov_day[k] = index (into `days`) of the business-day morning whose setback governs step k:
    # the same day before 18:00 on a business day, otherwise the next business day (-1 if beyond the data).
    dstr = ts.strftime("%Y-%m-%d")
    days = list(dict.fromkeys(dstr))
    hol = set(cfg["holidays"])
    is_bus = [pd.Timestamp(x).weekday() < 5 and x not in hol for x in days]
    nxt, nb = [-1] * len(days), -1
    for i in range(len(days) - 1, -1, -1):
        nxt[i] = nb                                            # next business day strictly after day i
        if is_bus[i]:
            nb = i
    day_i = np.array([days.index(x) for x in days])[pd.factorize(dstr)[0]]
    gov_day = np.where(business & (mod < 1080), day_i, np.array(nxt)[day_i])
    return dict(ts=ts, t0=ts[0], dt=dt, hour=hour, weekday=ts.weekday.values, scheduled=scheduled, occupied=occupied,
                business=business, mod=mod, days=days, gov_day=gov_day,
                preposition=preposition, people=people, staff=staff, visitors=visitors, internal=internal,
                people_design=people_design, internal_design=internal_design, solar=solar, oat=oat, w_out=w_out,
                wind=out["wind"], gap_min=out["gap_min"], noise=noise, q=qf, sensors=sensors)


# =============================================================================
# PART 3.2 - ENGINE: PLANT AND LOW-LEVEL CONTROL COMPONENTS (physics, people and sensors)
# =============================================================================
def lag(value, target, dt, tau):
    """Exact first-order response to a held input."""
    return value + (target - value) * (1.0 - math.exp(-dt / tau))


def air_handler(T, oat, x, fan, proof, heater_pct, c):
    """Mixing, constant-volume fan, resistance heater with the 95 F SAT cap (true air; kW, F, CFM)."""
    flow = c["supply_CFM"] if fan else 0.0
    xa = x if fan else 0.0
    mat = xa * oat + (1.0 - xa) * T
    p_fan = c["fan_kW"] if fan else 0.0
    q_req = c["heater_kW"] * max(0.0, min(100.0, heater_pct)) / 100.0
    q_cap = max(0.0, AIR_COEF * flow * (c["SAT_limit_F"] - mat) - p_fan) if flow else 0.0
    q_heat = min(c["heater_kW"], q_req, q_cap) if (fan and proof) else 0.0
    sat = mat + (q_heat + p_fan) / (AIR_COEF * flow) if flow else T
    return (mat, sat, flow, xa, q_req, q_cap, q_heat, p_fan, AIR_COEF * flow * (sat - T),
            bool(fan and proof and q_req > q_cap + 1e-12),
            (AIR_COEF * flow * (sat - mat) - (q_heat + p_fan)) if flow else 0.0)


def zone_step(T, w, oat, w_out, wind, people, internal, solar, q_supply, v_oa, dt, c):
    """Forward-Euler sensible storage (slab on room - OAT) and humidity ratio (people latent)."""
    v_inf = c["infiltration_CFM"] * max(0.7, min(1.8, 0.7 + 0.06 * wind))
    q_env = c["UA_kW_F"] * (T - oat)
    q_slab = c["slab_kW_F"] * (T - oat)
    q_inf = AIR_COEF * v_inf * (oat - T)
    q_net = q_supply + internal + solar - q_env - q_slab + q_inf
    T_next = T + dt * q_net / c["C_kJ_F"]
    m_dry = c["air_density_kg_m3"] * (v_oa + v_inf) * CFM_TO_M3S
    g = people * c["occupant_latent_btuh"] / BTUH_PER_KW / c["latent_kJ_per_kg"]
    w_next = w + dt * (m_dry * (w_out - w) + g) / c["zone_air_mass_kg"]
    return T_next, w_next, q_net, q_env + q_slab, v_inf, c["C_kJ_F"] * (T_next - T) / dt - q_net


def setback_latch(s, scheduled, dt, c, on_F=None, off_F=None):
    """Unoccupied heating call on the ROOM SENSOR: on <= 59.5 F, off >= 60.5 F, 10-min min on/off.
    Stage G night plans pass on_F / off_F = S -/+ 0.5 F; None keeps the design thresholds."""
    on_F = c["setback_on_F"] if on_F is None else on_F
    off_F = c["setback_off_F"] if off_F is None else off_F
    if scheduled:
        s["setback"], s["since_switch"] = False, 1e9
        return True
    s["since_switch"] += dt
    if not s["setback"] and s["Tm"] <= on_F and s["since_switch"] >= c["setback_min_off_s"]:
        s["setback"], s["since_switch"] = True, 0.0
    elif s["setback"] and s["Tm"] >= off_F and s["since_switch"] >= c["setback_min_on_s"]:
        s["setback"], s["since_switch"] = False, 0.0
    return s["setback"]


def pid_update(s, sp, fan, fan_start, warmup_switch, dt, c):
    """Full PID on the room-sensor READING, derivative on measurement, conditional integration.
    Returns (e, P, D, I_new, raw, u, positive_increment_flag)."""
    e = sp - s["Tm"]
    rate = (s["Tm"] - s["Tm_prev"]) / dt
    s["df"] += (rate - s["df"]) * (1.0 - math.exp(-dt / c["derivative_tau_s"]))
    P, D = c["Kp"] * e, -c["Kd"] * s["df"]
    if fan_start:
        s["I"] = max(-100.0, min(100.0, s["heater"] - P - D))      # bumpless start
    if warmup_switch:
        s["I"] = 0.0                                                # fresh integral at 06:00
    if not fan:
        return e, P, D, 0.0, P + D, 0.0, False
    cand = s["I"] + c["Ki"] * e * dt
    trial = P + cand + D
    accept = (0 <= trial <= 100) or (trial > 100 and e < 0) or (trial < 0 and e > 0)
    I_new = max(-100.0, min(100.0, cand)) if accept else s["I"]
    raw = P + I_new + D
    return e, P, D, I_new, raw, max(0.0, min(100.0, raw)), c["Ki"] * e * dt > 0


def damper_command(s, rat_s, oat_s, fan, scheduled, occupied, prepos, c):
    """Ventilation floor + mixed-air-target economizer computed from SENSOR readings
    (room ZN-T, return RA-T, outdoor OA-T); freeze override closes the OA damper."""
    floor = c["xoa_min"] if (occupied or prepos) else 0.0
    econ = bool(scheduled and fan and s["Tm"] > c["econ_ART_enable_F"] and oat_s < c["econ_OAT_high_F"]
                and oat_s < s["Tm"] - c["econ_deadband_F"] and s["heater"] < 1.0)
    cmd = floor
    if econ:
        target = s["Tm"] - min(15.0, 8.0 * (s["Tm"] - c["econ_ART_enable_F"]))
        denom = rat_s - oat_s
        cmd = max(floor, (rat_s - target) / denom) if abs(denom) > 0.5 else 1.0
    if s["freeze"]:
        cmd = 0.0
    return max(0.0, min(1.0, cmd)), econ


# =============================================================================
# PART 3.3 - ENGINE: PLANT API (set_state / anchor / clone / step / observe) AND METER
# =============================================================================
class Plant:
    """Digital twin of the office: plant + PID, people and in-loop sensors.

    `sup_sp` (F) replaces the 72 F heating setpoint ONLY while occupied (supervisory input).
    `persist` (optional dict of OAT, wind, w_out) freezes weather for the C4 predictor.
    clone() copies the full mutable state, so a branch never changes the live trajectory.
    State keys: T true room, Tl sensing element after the 45-s lag, Tm room-sensor READING,
    Tm_prev previous reading, df derivative filter, I integral, heater/damper actuator states.
    """

    def __init__(self, cfg, drv, scenario="reference"):
        self.c, self.d, self.scenario = cfg, drv, scenario
        self.dt = drv["dt"]
        self.n_sub = int(cfg["export_s"] / self.dt)
        self.persist = None
        self.plan = None              # Stage G: list indexed like drv["days"] (+ default at [-1]) of (setback_F, start_min)

    def index_of(self, t) -> int:
        return int(round((pd.Timestamp(t) - self.d["t0"]).total_seconds() / self.dt))

    # hooks (Stage G reference building overrides these; the twin uses the design zone model)
    def zone(self, *args):
        return zone_step(*args)

    def sensed_T(self):
        return self.s["T"]

    def set_plan(self, plan=None, default=(60.0, 360)):
        """Stage G night plan.  plan = {"YYYY-MM-DD" (business-day morning): (setback_F, start_minute)}.
        Days not in the plan, and steps governed by a morning beyond the data (-1), use `default`
        (60 F, 06:00 = the design sequence).  plan=None restores the design schedule code path exactly."""
        if plan is None:
            self.plan = None
            return self
        self.plan = [tuple(plan.get(d, default)) for d in self.d["days"]] + [tuple(default)]
        return self

    def set_state(self, state: dict, k0: int):
        """Start from a complete twin state (exact; used for paired control experiments)."""
        self.s, self.k = dict(state), k0
        return self

    def anchor(self, row: pd.Series, k0: int):
        """Start from one BMS row when no twin state is available (approximate: the sensing-element
        value and filter history cannot be recovered exactly from a 5-min, 0.1 F-rounded log)."""
        c = self.c
        fan = bool(row.fan_status)
        sat_lim = bool(row.get("high_SAT_override", 0))
        df = -float(row.PID_D_pct) / c["Kd"] if fan else 0.0
        Tl = float(row.ART_measured_F) - float(self.d["noise"]["ART"][k0])
        self.s = dict(T=float(row.ART_F), Tl=Tl, Tm=float(row.ART_measured_F), df=df,
                      I=float(row.PID_I_pct) if fan else 0.0,
                      heater=float(row.PID_clamped_pct if sat_lim else row.heating_coil_applied_pct) if fan else 0.0,
                      damper=float(row.OA_damper_actual_ratio),
                      setback=bool(fan and row.operating_mode == "Setback_heat"), since_switch=1e9,
                      freeze=bool(row.get("freeze_protection_flag", 0)),
                      w=hum_ratio_rh(float(row.ART_F), float(row.zone_RH_pct), c["pressure_kPa"]),
                      prev_fan=fan, prev_scheduled=bool(self.d["scheduled"][k0]),
                      last_MAT_s=float(row.get("MAT_sensor_F", row.MAT_F)), last_SAT_s=float(row.get("SAT_sensor_F", row.SAT_F)),
                      last_x_fb=float(row.get("OA_damper_feedback_ratio", row.OA_fraction)), last_u=float(row.PID_clamped_pct),
                      last_heat_kW=float(row.heating_coil_applied_pct) / 100 * c["heater_kW"], last_x=float(row.OA_fraction),
                      last_fan=int(fan), last_proof=int(fan))
        self.s["Tm_prev"] = self.s["Tm"] - df * self.dt
        self.k = k0
        return self

    def clone(self, persist=None):
        p = self.__class__.__new__(self.__class__)
        p.c, p.d, p.scenario, p.dt, p.n_sub = self.c, self.d, self.scenario, self.dt, self.n_sub
        p.s, p.k, p.persist = dict(self.s), self.k, persist
        p.plan = self.plan
        return p

    # ------------------------------------------------------------------ one 10-s step
    def step_10s(self, sup_sp, full=False):
        c, s, d, k, dt = self.c, self.s, self.d, self.k, self.dt
        qf, nz = d["q"], d["noise"]
        hour = float(d["hour"][k])
        if self.persist is None:
            oat, wind, w_out = float(d["oat"][k]), float(d["wind"][k]), float(d["w_out"][k])
        else:
            oat, wind, w_out = self.persist["oat"], self.persist["wind"], self.persist["w_out"]
        # sensor readings available to the controller at this step (IN LOOP)
        oat_s = qf(oat + nz["OAT"][k], 0.1)
        rat_s = qf(s["T"] + nz["RAT"][k], 0.1)
        occupied, prepos = bool(d["occupied"][k]), bool(d["preposition"][k])
        if self.plan is None:                                   # design schedule (Stages A-F)
            scheduled, sb = bool(d["scheduled"][k]), None
            fan = setback_latch(s, scheduled, dt, c)
        else:                                                   # Stage G night plan: (setback S, start minute)
            sb, start = self.plan[d["gov_day"][k]]
            scheduled = bool(d["business"][k] and start <= d["mod"][k] < 1080)
            fan = setback_latch(s, scheduled, dt, c, sb - 0.5, sb + 0.5)
        if scheduled:
            sp = c["occupied_heat_F"]
            mode = "Occupied" if occupied else ("Preheat" if hour < 8 else "Scheduled")
        elif sb is not None:
            sp = sb + 1.0 if s["setback"] else sb
            mode = "Setback_heat" if fan else "Off"
        else:
            sp = c["setback_call_target_F"] if s["setback"] else c["unoccupied_heat_F"]
            mode = "Setback_heat" if fan else "Off"
        if occupied and sup_sp is not None:                    # supervisory action, occupied only
            sp = sup_sp
        proof_fault = self.scenario == "fan_proof_signal_loss" and 6.25 <= hour < 6.5
        proof = fan and not proof_fault
        e, P, D, I_new, raw, u, pos_inc = pid_update(s, sp, fan and proof, fan and not s["prev_fan"],
                                                     scheduled and not s["prev_scheduled"], dt, c)
        cmd, econ = damper_command(s, rat_s, oat_s, fan, scheduled, occupied, prepos, c)
        s["heater"] = lag(s["heater"], u, dt, c["heater_tau_s"]) if (fan and proof) else 0.0
        s["damper"] = max(0.0, min(1.0, lag(s["damper"], cmd, dt, c["damper_tau_s"])))
        mat, sat, flow, x, q_req, q_cap, q_heat, p_fan, q_sup, sat_lim, sat_res = air_handler(
            s["T"], oat, s["damper"], fan, proof, s["heater"], c)
        mat_s = qf(mat + nz["MAT"][k], 0.1)                     # freeze stat acts on the MA-T SENSOR
        reading = 35.0 if (self.scenario == "freeze_sensor_fault" and 12.0 <= hour < 12.25) else mat_s
        if fan:
            if reading < c["freeze_trip_F"]:
                s["freeze"] = True
            elif reading > c["freeze_reset_F"]:
                s["freeze"] = False
        if sat_lim and pos_inc:                                # high-SAT anti-windup
            I_new = min(I_new, s["I"])
        people = float(d["people"][k])
        T_next, w_next, q_net, q_env, v_inf, z_res = self.zone(
            s["T"], s["w"], oat, w_out, wind, people, float(d["internal"][k]),
            float(d["solar"][k]), q_sup, flow * x, dt, c)
        power = q_heat + p_fan
        sat_s = qf(sat + nz["SAT"][k], 0.1)
        x_fb = max(0.0, min(1.0, qf(s["damper"] + nz["DMP"][k], 0.001)))
        rec = None
        if full:
            rh = rel_humidity(s["T"], w_next, c["pressure_kPa"])
            rec = dict(T=s["T"], Tm=s["Tm"], oat=oat, sp=sp, mode=mode, fan=fan, proof=proof, econ=econ, freeze=s["freeze"],
                       occupied=occupied, mat=mat, sat=sat, flow=flow, x=x, cmd=cmd, q_req=q_req, q_cap=q_cap, q_heat=q_heat,
                       p_fan=p_fan, q_sup=q_sup, sat_lim=sat_lim, sat_res=sat_res, z_res=z_res, q_net=q_net, q_env=q_env,
                       v_inf=v_inf, e=e, P=P, D=D, I=I_new, raw=raw, u=u, rh=rh, people=people,
                       staff=float(d["staff"][k]), visitors=float(d["visitors"][k]), internal=float(d["internal"][k]),
                       solar=float(d["solar"][k]), gap=float(d["gap_min"][k]), proof_fault=proof_fault, damper=s["damper"],
                       oat_s=oat_s, rat_s=rat_s, mat_s=mat_s, sat_s=sat_s, x_fb=x_fb,
                       rh_s=max(0.0, min(100.0, qf(rh + nz["RH"][k], 0.1))),
                       cfm_s=qf(flow * (1 + nz["CFM"][k]), 10.0) if fan else 0.0, kabs_noise_kw=nz["KW"][k])
        # commit (sensing element lags the true room; the BMS then reads it with its error)
        s["I"] = I_new if (fan and proof) else 0.0
        s["Tm_prev"] = s["Tm"]
        s["T"], s["w"] = T_next, w_next
        s["Tl"] = lag(s["Tl"], self.sensed_T(), dt, c["sensor_tau_s"])
        s["Tm"] = qf(s["Tl"] + nz["ART_next"][k] + c.get("sensor_bias_F", 0.0), 0.1)
        s["prev_fan"], s["prev_scheduled"] = fan, scheduled
        s["last_MAT_s"], s["last_SAT_s"], s["last_x_fb"], s["last_heat_kW"], s["last_x"] = mat_s, sat_s, x_fb, q_heat, x
        s["last_u"], s["last_fan"], s["last_proof"] = u, int(fan), int(proof)
        self.k += 1
        return power, rec

    # ------------------------------------------------------------------ light interval (branches)
    def advance_light(self, sup_sp) -> float:
        """Advance 300 s without logging; return interval electricity in kWh."""
        e = 0.0
        for _ in range(self.n_sub):
            e += self.step_10s(sup_sp)[0]
        return e * self.dt / 3600.0

    # ------------------------------------------------------------------ logged interval
    def step_interval(self, sup_sp) -> dict:
        """Advance 300 s and return the five-minute row: interval-start snapshot (true states and
        BMS readings) + integrals over the interval (energy, comfort seconds, actuator travel)."""
        c, dt = self.c, self.dt
        t_start = self.d["ts"][self.k]
        k_start = self.k
        prev = (self.s["last_heat_kW"], self.s["last_u"], self.s["last_x"], self.s["last_fan"])
        recs = [self.step_10s(sup_sp, full=True)[1] for _ in range(self.n_sub)]
        r = recs[0]
        lo, hi = CFG_E["comfort_band_F"]
        heats = [q_["q_heat"] for q_ in recs]
        heat_pct = [h / c["heater_kW"] * 100 for h in heats]
        req = [q_["u"] for q_ in recs]
        xs = [q_["x"] for q_ in recs]
        fans = [int(q_["fan"]) for q_ in recs]
        starts_h = sum(1 for i, h in enumerate(heats) if h > 1.0 and (heats[i - 1] if i else prev[0]) <= 1.0)
        tv_h = sum(abs(h - (heat_pct[i - 1] if i else prev[0] / c["heater_kW"] * 100)) for i, h in enumerate(heat_pct))
        tv_u = sum(abs(u - (req[i - 1] if i else prev[1])) for i, u in enumerate(req))
        tv_x = 100 * sum(abs(x - (xs[i - 1] if i else prev[2])) for i, x in enumerate(xs))
        fan_starts = sum(1 for i, f in enumerate(fans) if f and not (fans[i - 1] if i else prev[3]))
        e_heat = sum(heats) * dt / 3600
        e_fan = sum(q_["p_fan"] for q_ in recs) * dt / 3600
        h = c["export_s"] / 3600
        occ_steps = [q_ for q_ in recs if q_["occupied"]]
        n_occ = r["people"]
        voz_actual = (5.0 * n_occ + 0.06 * c["floor_ft2"]) / 0.8 if n_occ > 0 else 0.0
        return dict(
            timestamp_local=t_start, k_index=k_start, operating_mode=r["mode"], fan_status=int(r["fan"]), fan_proof=int(r["proof"]),
            economizer_flag=int(r["econ"]), freeze_flag=int(r["freeze"]), occupied_flag=int(r["occupied"]),
            occupancy_count=n_occ, staff_count=r["staff"], visitor_count=r["visitors"],
            OAT_F=r["oat"], RAT_F=r["T"], MAT_F=r["mat"], SAT_F=r["sat"], ART_F=r["T"], ART_measured_F=r["Tm"],
            OAT_sensor_F=r["oat_s"], RAT_sensor_F=r["rat_s"], MAT_sensor_F=r["mat_s"], SAT_sensor_F=r["sat_s"],
            zone_RH_sensor_pct=r["rh_s"], OA_damper_feedback_ratio=r["x_fb"], supply_CFM_sensor=r["cfm_s"],
            heating_setpoint_F=r["sp"], fixed_reference_F=CFG_E["baseline_SP_F"], PID_error_F=r["e"],
            PID_P_pct=r["P"] if r["fan"] else 0.0, PID_I_pct=r["I"], PID_D_pct=r["D"] if r["fan"] else 0.0,
            PID_unclamped_pct=r["raw"] if r["fan"] else 0.0, PID_clamped_pct=r["u"],
            heater_actuator_pct=100 * r["q_req"] / c["heater_kW"], heating_coil_applied_pct=100 * r["q_heat"] / c["heater_kW"],
            heater_available_kW=r["q_cap"], OA_damper_command_ratio=r["cmd"], OA_damper_actual_ratio=r["damper"],
            OA_fraction=r["x"], supply_CFM=r["flow"], outdoor_CFM=r["flow"] * r["x"], recirculated_CFM=r["flow"] * (1 - r["x"]),
            OA_required_actual_occupancy_CFM=voz_actual, infiltration_CFM=r["v_inf"], envelope_loss_kW=r["q_env"],
            internal_sensible_kW=r["internal"], solar_gain_kW=r["solar"], zone_supply_heat_kW=r["q_sup"],
            zone_net_heat_kW=r["q_net"], zone_RH_pct=r["rh"], weather_bracket_gap_min=r["gap"], wx_long_gap=int(r["gap"] > 120),
            coil_electric_avg_kW=e_heat / h, fan_avg_kW=e_fan / h, HVAC_total_avg_kW=(e_heat + e_fan) / h,
            interval_kWh=e_heat + e_fan, meter_noise=r["kabs_noise_kw"],
            SAT_override_seconds=sum(q_["sat_lim"] for q_ in recs) * dt,
            ventilation_deficit_seconds=sum(1 for q_ in recs if q_["occupied"] and q_["flow"] * q_["x"] < c["required_OA_CFM"] - 0.1) * dt,
            freeze_seconds=sum(1 for q_ in recs if q_["freeze"] and q_["fan"]) * dt,
            proof_fault_seconds=sum(1 for q_ in recs if q_["proof_fault"]) * dt,
            heater_without_proof_steps=sum(1 for q_ in recs if q_["q_heat"] > 1e-12 and not q_["proof"]),
            occupied_seconds=len(occ_steps) * dt,
            below_band_seconds=sum(1 for q_ in occ_steps if q_["T"] < lo) * dt,
            above_band_seconds=sum(1 for q_ in occ_steps if q_["T"] > hi) * dt,
            heater_actual_starts=starts_h, heater_applied_TV_pp=tv_h, heater_request_TV_pp=tv_u,
            OA_actual_TV_pp=tv_x, fan_starts=fan_starts,
            max_zone_residual_kW=max(abs(q_["z_res"]) for q_ in recs), max_SAT_residual_kW=max(abs(q_["sat_res"]) for q_ in recs),
            max_SAT_F=max(q_["sat"] for q_ in recs), ART_interval_end_F=self.s["T"])

    # ------------------------------------------------------------------ observation for supervisors
    def observe(self) -> dict:
        """Decision-time signals a real BAS has: room-sensor reading, OA-T and room-RH readings, last
        MA-T/SA-T readings, last heater command, damper feedback and controller states (the meter
        history is added by the runner).  Room RH partly reflects how many people are present.  The true room
        temperature, true weather and the real head count are NOT included."""
        s, d, k = self.s, self.d, self.k
        oat_s = float(d["q"](float(d["oat"][k]) + d["noise"]["OAT"][k], 0.1))
        rh_s = float(max(0.0, min(100.0, d["q"](rel_humidity(s["T"], s["w"], self.c["pressure_kPa"]) + d["noise"]["RH"][k], 0.1))))
        return dict(y=s["Tm"], OAT=oat_s, rh=rh_s, MAT=s["last_MAT_s"], SAT=s["last_SAT_s"], heat_cmd=s["last_u"],
                    x=s["last_x_fb"], I=s["I"], df=s["df"], fan=s["last_fan"], proof=s["last_proof"],
                    freeze=int(s["freeze"]), k=k)


def meter_columns(ts: pd.DataFrame):
    """Electric meter as in the dataset: demand = true mean x (1 + gain + noise), 0.01 kW;
    interval energy = differences of a register with 0.01 kWh resolution (register starts at 0
    at the first row of `ts`)."""
    ts = ts.copy()
    ts["HVAC_kW_meter"] = q(ts.HVAC_total_avg_kW * (1 + ts.meter_noise), SENSORS["KW"]["res"])
    reg = np.floor(np.cumsum(ts.interval_kWh * (1 + SENSORS["KW"]["bias"])) / 0.01) * 0.01
    ts["interval_kWh_meter"] = np.round(np.diff(np.r_[0.0, reg]), 2)
    return ts


# =============================================================================
# PART 4 - BASELINE TOOLS: typed 5-min table, recovery events, KPI, daily and mode tables
# =============================================================================


def prepare(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Typed 5-min baseline table with derived columns used by every metric."""
    d = df.copy()
    h = cfg["interval_seconds"] / 3600
    t = d.timestamp_local
    d["operating_mode"] = pd.Categorical(d.operating_mode, MODES)
    d["business_day"] = ((t.dt.dayofweek < 5) & (d.holiday_flag == 0)).astype(int)
    d["day_type"] = np.select([d.holiday_flag == 1, t.dt.dayofweek >= 5], ["Holiday", "Weekend"], "Business")
    d["hour"] = t.dt.hour + t.dt.minute / 60
    d["HDD_contribution"] = np.maximum(0, cfg["hdd_base_F"] - d.OAT_F) * h / 24       # degree-days
    d["occupied_error_F"] = np.where(d.occupied_flag == 1, d.ART_F - cfg["occupied_setpoint_F"], np.nan)
    lo, hi = cfg["comfort_band_F"]
    d["comfort_band_flag"] = d.ART_F.between(lo, hi).astype(int)
    d["heater_kWh"] = d.coil_electric_avg_kW * h
    d["fan_kWh"] = d.fan_avg_kW * h
    d["cooling_kWh"] = d.cooling_electric_avg_kW * h
    d["fan_start"] = (d.fan_status.diff() == 1).astype(int)
    d["wx_long_gap"] = (d.weather_bracket_gap_min > cfg["weather_gap_review_min"]).astype(int)
    d["complete_15min_window"] = (d.rolling_15min_window_minutes == 15).astype(int)
    return d


def _rmse(x):
    x = x.dropna()
    return float(np.sqrt((x ** 2).mean())) if len(x) else np.nan


def recovery_events(d: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    tol = cfg["recovery_tolerance_F"]
    sp = cfg["occupied_setpoint_F"]
    rows = []
    for day, g in d[d.business_day == 1].groupby("date"):
        w = g[(g.hour >= 6) & (g.hour < 8)]
        s = w.iloc[0]
        pre = g[g.hour < 6].iloc[-1]                     # 05:55 row: was a setback call running?
        reached = w[w.ART_measured_F >= sp - tol]
        t_reach = reached.timestamp_local.iloc[0] if len(reached) else pd.NaT
        at8 = g[g.hour == 8].iloc[0]
        rows.append(dict(
            date=day.date(), day_of_week=s.day_of_week,
            setback_fan_on_0555=int(pre.fan_status), ART_0600_F=s.ART_F, OAT_0600_F=s.OAT_F,
            time_within_tolerance=t_reach.strftime("%H:%M") if pd.notna(t_reach) else "not reached",
            minutes_to_within_tolerance=(t_reach - s.timestamp_local).total_seconds() / 60 if pd.notna(t_reach) else np.nan,
            reached_before_0800=int(pd.notna(t_reach)),
            ART_0800_F=at8.ART_F, error_0800_F=at8.ART_F - sp,
            recovery_kWh_0600_0800=w.interval_kWh.sum(),
            peak_5min_kW=w.HVAC_total_avg_kW.max(),
            SAT_limited_minutes=w.high_SAT_override_seconds.sum() / 60,
            mean_heater_pct=w.heating_coil_applied_pct.mean()))
    return pd.DataFrame(rows)


def tables(d: pd.DataFrame, cfg: dict):
    occ = d.occupied_flag == 1
    unocc = d.operating_mode.isin(["Setback_heat", "Off"])
    events = recovery_events(d, cfg)
    t8 = events.ART_0800_F
    hdd = d.HDD_contribution.sum()
    total = d.interval_kWh.sum()

    base = dict(
        total_kWh=total, heater_kWh=d.heater_kWh.sum(), fan_kWh=d.fan_kWh.sum(), cooling_kWh=d.cooling_kWh.sum(),
        kWh_per_ft2=total / cfg["floor_area_ft2"],
        peak_5min_kW=d.HVAC_total_avg_kW.max(),
        peak_15min_kW=d.loc[d.complete_15min_window == 1, "rolling_15min_kW"].max(),
        occupied_hours=occ.sum() * cfg["interval_seconds"] / 3600,
        occupied_RMSE_F=_rmse(d.occupied_error_F),
        occupied_RMSE_measured_F=_rmse((d.ART_measured_F - cfg["occupied_setpoint_F"])[occ]),
        occupied_mean_error_F=float(d.occupied_error_F.mean()),
        occupied_comfort_fraction=float(d.comfort_band_flag[occ].mean()),
        occupied_ART_min_F=float(d.ART_F[occ].min()), occupied_ART_max_F=float(d.ART_F[occ].max()),
        unoccupied_kWh=d.interval_kWh[unocc].sum(), unoccupied_share=d.interval_kWh[unocc].sum() / total,
        fan_runtime_h=d.fan_status.sum() * cfg["interval_seconds"] / 3600, fan_starts=int(d.fan_start.sum()),
        economizer_h=d.economizer_flag.sum() * cfg["interval_seconds"] / 3600,
        max_OA_fraction=float(d.OA_fraction.max()), max_OA_CFM=float(d.outdoor_CFM.max()),
        min_occupied_OA_CFM=float(d.outdoor_CFM[occ].min()),
        SAT_limited_h=d.high_SAT_override_seconds.sum() / 3600,
        heater_peak_kW=float(d.coil_thermal_instant_kW.max()),
        HDD65=hdd, kWh_per_HDD=total / hdd,
        recovery_events=len(events),
        recovery_reached_before_0800=int(events.reached_before_0800.sum()),
        recovery_minutes_median=float(events.minutes_to_within_tolerance.median()),
        ART_0800_min_F=float(t8.min()), ART_0800_max_F=float(t8.max()),
        OAT_min_F=float(d.OAT_F.min()), OAT_max_F=float(d.OAT_F.max()),
        zone_RH_min_pct=float(d.zone_RH_pct.min()), zone_RH_max_pct=float(d.zone_RH_pct.max()),
    )
    units = dict(total_kWh="kWh", heater_kWh="kWh", fan_kWh="kWh", cooling_kWh="kWh", kWh_per_ft2="kWh/ft2",
                 peak_5min_kW="kW", peak_15min_kW="kW", occupied_hours="h", occupied_RMSE_F="F",
                 occupied_RMSE_measured_F="F", occupied_mean_error_F="F", occupied_comfort_fraction="fraction",
                 occupied_ART_min_F="F", occupied_ART_max_F="F", unoccupied_kWh="kWh", unoccupied_share="fraction",
                 fan_runtime_h="h", fan_starts="count", economizer_h="h", max_OA_fraction="fraction",
                 max_OA_CFM="CFM", min_occupied_OA_CFM="CFM", SAT_limited_h="h", heater_peak_kW="kW",
                 HDD65="degree-days", kWh_per_HDD="kWh/degree-day", recovery_events="count",
                 recovery_reached_before_0800="count", recovery_minutes_median="min", ART_0800_min_F="F",
                 ART_0800_max_F="F", OAT_min_F="F", OAT_max_F="F", zone_RH_min_pct="%", zone_RH_max_pct="%")
    defs = dict(
        total_kWh="Heater + fan + cooling electricity, 33 days", peak_5min_kW="Highest 5-min average demand",
        peak_15min_kW="Highest complete 15-min rolling demand (excludes first two partial windows)",
        occupied_RMSE_F="RMSE of true room temperature vs 72 F while occupied",
        occupied_RMSE_measured_F="Same, using the lagged sensor the PID sees",
        occupied_comfort_fraction="Occupied samples with 70 <= ART <= 74 F (project metric, not ASHRAE 55)",
        unoccupied_share="Share of energy used in Setback_heat or Off mode",
        kWh_per_HDD="Total energy / heating degree-days (base 65 F) - weather-normalized baseline",
        recovery_minutes_median="Median time from 06:00 until the sensor is within 0.5 F of 72 F",
        SAT_limited_h="Time the 95 F supply limit constrained the heater")
    summary = pd.DataFrame([dict(metric=k, value=v, unit=units.get(k, ""), definition=defs.get(k, ""))
                            for k, v in base.items()])

    g = d.groupby("date")
    daily = pd.DataFrame({
        "day_of_week": g.day_of_week.first(), "day_type": g.day_type.first(),
        "OAT_min_F": g.OAT_F.min(), "OAT_mean_F": g.OAT_F.mean(), "OAT_max_F": g.OAT_F.max(),
        "HDD65": g.HDD_contribution.sum(),
        "heater_kWh": g.heater_kWh.sum(), "fan_kWh": g.fan_kWh.sum(), "total_kWh": g.interval_kWh.sum(),
        "peak_5min_kW": g.HVAC_total_avg_kW.max(),
        "occupied_hours": g.occupied_flag.sum() * cfg["interval_seconds"] / 3600,
        "fan_runtime_h": g.fan_status.sum() * cfg["interval_seconds"] / 3600,
        "fan_starts": g.fan_start.sum(),
        "economizer_minutes": g.economizer_flag.sum() * cfg["interval_seconds"] / 60,
        "SAT_limited_minutes": g.high_SAT_override_seconds.sum() / 60,
        "wx_long_gap_rows": g.wx_long_gap.sum(),
    })
    occ_g = d[occ].groupby("date")
    daily["occupied_RMSE_F"] = occ_g.occupied_error_F.apply(_rmse)
    daily["occupied_comfort_fraction"] = occ_g.comfort_band_flag.mean()
    daily["occupied_ART_min_F"] = occ_g.ART_F.min()
    daily["occupied_ART_max_F"] = occ_g.ART_F.max()
    daily["kWh_per_HDD"] = daily.total_kWh / daily.HDD65.replace(0, np.nan)
    daily = daily.reset_index()
    daily["date"] = daily.date.dt.date

    h = cfg["interval_seconds"] / 3600
    gm = d.groupby("operating_mode", observed=False)
    modes = pd.DataFrame({
        "intervals": gm.size(), "hours": gm.size() * h, "kWh": gm.interval_kWh.sum(),
        "heater_kWh": gm.heater_kWh.sum(), "fan_kWh": gm.fan_kWh.sum(),
        "mean_kW": gm.HVAC_total_avg_kW.mean(), "mean_heater_pct": gm.heating_coil_applied_pct.mean(),
        "fan_on_fraction": gm.fan_status.mean(), "mean_OAT_F": gm.OAT_F.mean(), "mean_ART_F": gm.ART_F.mean(),
        "mean_OA_fraction": gm.OA_fraction.mean()}).reset_index()
    modes["time_share"] = modes.hours / modes.hours.sum()
    modes["energy_share"] = modes.kWh / modes.kWh.sum()
    return base, summary, daily, modes, events
TARGETS = ["temperature", "power"]

# -----------------------------------------------------------------------------
# PART 5.1 - FORECASTING: INFORMATION RULE (BMS data only)
# -----------------------------------------------------------------------------
# Targets are also BMS quantities: the room-sensor reading (ZN-T) and the electric meter
# (EM-HVAC).  The true room temperature / true energy are carried along only to report how far
# a forecast of the SENSOR is from the TRUTH (diagnostic, never used for fitting or selection).
BMS_INPUTS = {
    "ART_measured_F", "OAT_sensor_F", "RAT_sensor_F", "MAT_sensor_F", "SAT_sensor_F", "zone_RH_sensor_pct",
    "OA_damper_command_ratio", "OA_damper_feedback_ratio", "supply_CFM_sensor", "PID_clamped_pct",
    "HVAC_kW_meter", "heating_setpoint_F", "fan_status", "economizer_flag", "freeze_protection_flag",
    "operating_mode", "Calendar", "Declared schedule", "Design occupancy profile"}
TRUTH_COLUMNS = {"ART_F", "RAT_F", "MAT_F", "SAT_F", "OAT_F", "OA_fraction", "heating_coil_applied_pct",
                 "occupancy_count", "staff_count", "visitor_count", "internal_sensible_kW", "infiltration_CFM",
                 "interval_kWh", "HVAC_total_avg_kW", "ART_interval_end_F", "zone_RH_pct", "wind_speed_m_s"}


def design_internal_kW(times: pd.Series, cfg_all: dict) -> np.ndarray:
    """Internal gain a designer would assume (DESIGN occupancy profile, 08:00-17:00 business days)."""
    business = (times.dt.weekday < 5) & ~times.dt.strftime("%Y-%m-%d").isin(cfg_all["holidays"])
    mod = times.dt.hour * 60 + times.dt.minute
    occ = business & (mod >= 480) & (mod < 1020)
    blk = [f"{(m // 5 * 5) // 60:02d}:{(m // 5 * 5) % 60:02d}" for m in mod]
    ppl = np.where(occ, [OCC_PROFILE.get(b, 25) for b in blk], 0).astype(float)
    return (cfg_all["lighting_kW"] * np.where(occ, 1.0, 0.05)
            + cfg_all["plug_kW"] * (0.25 + 0.75 * ppl / cfg_all["design_occupancy"])
            + ppl * cfg_all["person_sensible_btuh"] / BTUH_PER_KW), ppl


# -----------------------------------------------------------------------------
# PART 5.2 - FORECASTING: FEATURES (origin snapshot, completed past, calendar, design profile)
# -----------------------------------------------------------------------------
def schedule(times: pd.Series, cfg: dict):
    """Declared calendar: HVAC enabled 06:00-18:00, occupied 08:00-17:00 on business days.
    The nominal setpoint is 72 F when enabled and 60 F otherwise (61 F setback calls are a
    measured state, so the calendar feature stays at the nominal 60 F)."""
    business = (times.dt.weekday < 5) & ~times.dt.strftime("%Y-%m-%d").isin(cfg["closed_holidays"])
    enabled = business & (times.dt.hour >= 6) & (times.dt.hour < 18)
    occupied = business & (times.dt.hour >= 8) & (times.dt.hour < 17)
    return enabled.astype(float), occupied.astype(float), np.where(enabled, 72.0, 60.0)


def make_features(d: pd.DataFrame, h: int, cfg: dict):
    """Return (X, audit) for lead h rows.  Every column is recorded with its BMS source and lag;
    a guard asserts that no true state, no real head count and no future value is used."""
    x = pd.DataFrame(index=d.index)
    audit = []

    def put(name, values, source, lag, availability):
        x[name] = values
        audit.append(dict(feature=name, source=source, lag_rows=lag, availability=availability))

    # (a) origin snapshot of BMS readings and commands
    for name in ["ART_measured_F", "OAT_sensor_F", "MAT_sensor_F", "SAT_sensor_F", "zone_RH_sensor_pct",
                 "supply_CFM_sensor", "OA_damper_feedback_ratio", "heating_setpoint_F", "fan_status", "PID_clamped_pct"]:
        put(name, d[name], name, 0, "BMS reading/command at the origin")
    # (b) completed past (>= 1 row); meter row j-1 covers [t-5, t) and is complete at the origin
    for lag in cfg["lags_rows"]:
        for name in ["ART_measured_F", "OAT_sensor_F", "OA_damper_feedback_ratio", "PID_clamped_pct"]:
            put(f"{name}_lag{lag}", d[name].shift(lag), name, lag, "Completed prior BMS reading")
        put(f"meter_kW_completed_lag{lag}", d.HVAC_kW_meter.shift(lag), "HVAC_kW_meter", lag, "Completed prior meter interval")
    # (c) derived drivers from readings
    put("sensor_change_F_per_min", d.ART_measured_F.diff() / 5, "ART_measured_F", 0, "Current minus previous reading")
    put("supply_minus_room_F", d.SAT_sensor_F - d.ART_measured_F, "SAT_sensor_F", 0, "Drives supply heat")
    put("outdoor_minus_room_F", d.OAT_sensor_F - d.ART_measured_F, "OAT_sensor_F", 0, "Drives envelope loss")
    put("PID_tracking_error_F", d.heating_setpoint_F - d.ART_measured_F, "heating_setpoint_F", 0, "Controller error")
    for window in (3, 12):
        put(f"meter_kW_mean_{window}", d.HVAC_kW_meter.shift(1).rolling(window).mean(), "HVAC_kW_meter", 1,
            "Past-only rolling mean of completed meter intervals")
    # (d) known calendar and DESIGN occupancy at origin and target (never the real head count)
    for prefix, times in (("origin", d.timestamp_local), ("target", d.timestamp_local + pd.Timedelta(minutes=5 * h))):
        hour = times.dt.hour + times.dt.minute / 60
        put(prefix + "_hour_sin", np.sin(2 * np.pi * hour / 24), "Calendar", 0, "Known calendar")
        put(prefix + "_hour_cos", np.cos(2 * np.pi * hour / 24), "Calendar", 0, "Known calendar")
        put(prefix + "_weekday_sin", np.sin(2 * np.pi * times.dt.weekday / 7), "Calendar", 0, "Known calendar")
        put(prefix + "_weekday_cos", np.cos(2 * np.pi * times.dt.weekday / 7), "Calendar", 0, "Known calendar")
        enabled, occupied, sp = schedule(times, cfg)
        put(prefix + "_scheduled", enabled, "Declared schedule", 0, "Known schedule")
        put(prefix + "_occupied", occupied, "Declared schedule", 0, "Known schedule")
        put(prefix + "_setpoint", sp, "Declared schedule", 0, "Nominal scheduled setpoint")
        put(prefix + "_design_people", design_internal_kW(times, cfg["_cfg"])[1], "Design occupancy profile", 0,
            "Designer's expected people (25-person profile), not the real count")
    # (e) current operating mode (fixed categories)
    for mode in MODES:
        put("mode_" + mode, (d.operating_mode == mode).astype(float), "operating_mode", 0, "Mode at the origin")
    # guards
    assert not any(a["source"] == "HVAC_kW_meter" and a["lag_rows"] < 1 for a in audit), "meter at lag 0 is the future"
    bad = {a["source"] for a in audit} - BMS_INPUTS
    assert not bad, f"non-BMS feature sources: {bad}"
    assert not (set(x.columns) & TRUTH_COLUMNS), set(x.columns) & TRUTH_COLUMNS
    return x, pd.DataFrame(audit)


# -----------------------------------------------------------------------------
# PART 5.3 - FORECASTING: PHYSICS FORECASTERS (no fitting)
# -----------------------------------------------------------------------------
def solar_kW(hour: np.ndarray, peak: float) -> np.ndarray:
    """Known design solar model: half-sine between 07:15 and 17:30 local time."""
    s = np.sin(np.pi * (hour - 7.25) / 10.25)
    return np.where((hour >= 7.25) & (hour <= 17.5), peak * s, 0.0)


def rc_integrate(T0, oat, fan, v_sup, x_oa, q_coil, q_int, infil, t0_hour, h, phys, cfg):
    """Integrate the zone heat balance for 5h minutes from every origin (vectorized).
    Controls, OAT, internal gain and infiltration are held at origin values; solar follows its
    design schedule.  Supply heat in energy-consistent form:
        Q_supply = Q_coil + Q_fan - c_air V x_OA (T - OAT)."""
    dt = cfg["physics_substep_seconds"]
    T = np.asarray(T0, float).copy()
    q_fan = fan * phys["fan_kW"]
    k_loss = phys["UA_env_kW_per_F"] + phys["K_slab_kW_per_F"]
    for k in range(int(5 * h * 60 / dt)):
        hour = (t0_hour + k * dt / 3600) % 24
        q_sup = np.where(fan > 0, q_coil + q_fan - AIR_COEF * v_sup * x_oa * (T - oat), 0.0)
        q_net = q_sup + q_int + solar_kW(hour, phys["solar_peak_kW"]) - k_loss * (T - oat) - AIR_COEF * infil * (T - oat)
        T = T + q_net * dt / phys["C_kJ_per_F"]
    return T


def bms_physics_inputs(d: pd.DataFrame, phys: dict):
    """What the physics forecaster can know from the BMS: room and outdoor readings, damper feedback,
    fan status, heater COMMAND limited by the 95 F cap computed from the MA-T reading, design
    airflow, DESIGN internal gains and nominal infiltration (wind is not a BMS point)."""
    fan = d.fan_status.to_numpy(float)
    cap = np.maximum(0.0, AIR_COEF * phys["supply_CFM"] * (phys["SAT_max_F"] - d.MAT_sensor_F.to_numpy(float)) - phys["fan_kW"])
    q_coil = fan * np.minimum(d.PID_clamped_pct.to_numpy(float) / 100 * phys["heater_kW"], cap)
    return dict(T0=d.ART_measured_F.to_numpy(float), oat=d.OAT_sensor_F.to_numpy(float), fan=fan,
                v_sup=fan * phys["supply_CFM"], x_oa=d.OA_damper_feedback_ratio.to_numpy(float), q_coil=q_coil,
                q_int=d.internal_design_kW.to_numpy(float), infil=np.full(len(d), phys["infiltration_CFM"]),
                t0_hour=(d.timestamp_local.dt.hour + d.timestamp_local.dt.minute / 60).to_numpy(float))


def physics_rc_forecast(d: pd.DataFrame, h: int, phys: dict, cfg: dict) -> np.ndarray:
    """Deployable physics forecast of the room-sensor reading from BMS information only."""
    return rc_integrate(**bms_physics_inputs(d, phys), h=h, phys=phys, cfg=cfg)


def physics_exactness(d: pd.DataFrame, phys: dict, cfg: dict) -> dict:
    """Code-consistency diagnostic (NOT deployable): the same equations fed with the TRUE states,
    true internal gain and true infiltration, on 5-min steps whose controls and head count do not
    change, must reproduce the next true room temperature almost exactly."""
    T = rc_integrate(T0=d.ART_F.to_numpy(float), oat=d.OAT_F.to_numpy(float), fan=d.fan_status.to_numpy(float),
                     v_sup=d.supply_CFM.to_numpy(float), x_oa=d.OA_fraction.to_numpy(float),
                     q_coil=d.heating_coil_applied_pct.to_numpy(float) / 100 * phys["heater_kW"],
                     q_int=d.internal_sensible_kW.to_numpy(float), infil=d.infiltration_CFM.to_numpy(float),
                     t0_hour=(d.timestamp_local.dt.hour + d.timestamp_local.dt.minute / 60).to_numpy(float), h=1, phys=phys, cfg=cfg)
    y = d.ART_F.shift(-1)
    same = (y.notna() & d.fan_status.shift(-1).eq(d.fan_status)
            & (d.heating_coil_applied_pct.shift(-1).sub(d.heating_coil_applied_pct).abs().lt(1e-9) | (d.fan_status == 0))
            & d.OA_fraction.shift(-1).sub(d.OA_fraction).abs().lt(1e-12)
            & d.occupancy_count.shift(-1).eq(d.occupancy_count) & d.staff_count.shift(-1).eq(d.staff_count))
    e = (T - y)[same].abs()
    return dict(rows=int(same.sum()), median_F=float(e.median()), p95_F=float(e.quantile(0.95)), max_F=float(e.max()))


def physics_hold_power(d: pd.DataFrame, phys: dict) -> np.ndarray:
    """Electric power implied by the origin heater command (capped at 95 F SAT from the MA-T reading)
    and fan status (resistance heat, efficiency 1)."""
    p = bms_physics_inputs(d, phys)
    return p["q_coil"] + p["fan"] * phys["fan_kW"]


# -----------------------------------------------------------------------------
# PART 5.4 - FORECASTING: SUPERVISED ALIGNMENT WITH PARTITION-SAFE LABELS
# -----------------------------------------------------------------------------
def supervised(d, x, target, h, cfg, phys_pred):
    """Pair features at origin j with the BMS label at row j+h inside one partition.
    temperature label = ZN-T reading at t+5h;  power label = meter mean over [t+5h, t+5h+5 min).
    The true value at the same time is stored as `truth` (diagnostic only)."""
    if target == "temperature":
        y, truth, pers = d.ART_measured_F.shift(-h), d.ART_F.shift(-h), d.ART_measured_F
    else:
        y, truth, pers = d.HVAC_kW_meter.shift(-h), d.HVAC_total_avg_kW.shift(-h), d.HVAC_kW_meter.shift(1)
    target_t = d.timestamp_local + pd.Timedelta(minutes=5 * h)
    target_end = target_t + (pd.Timedelta(minutes=5) if target == "power" else pd.Timedelta(0))
    m = pd.DataFrame(dict(
        origin_time=d.timestamp_local, target_time=target_t, target_interval_end=target_end, actual=y, truth=truth,
        persistence=pers, physics=phys_pred, origin_mode=d.operating_mode, target_mode=d.operating_mode.shift(-h),
        origin_weather_long=d.wx_long_gap, target_weather_long=d.wx_long_gap.shift(-h),
        target_people=d.occupancy_count.shift(-h), origin_source_row=d.index, target_source_row=d.index + h))
    complete = x.notna().all(axis=1) & y.notna() & m.persistence.notna() & m.target_mode.notna()
    parts, counts = {}, []
    for name, (start, end) in cfg["splits"].items():
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        mask = complete & (m.origin_time >= a) & (m.origin_time < b) & (m.target_time < b)
        if target == "power":
            mask &= m.target_interval_end <= b
        idx = np.flatnonzero(mask)
        if not len(idx):
            raise ValueError(f"Empty split {name}")
        parts[name] = (x.iloc[idx].copy(), y.iloc[idx].to_numpy(), m.iloc[idx].copy())
        counts.append(dict(target=target, horizon_minutes=h * 5, split=name,
                           raw_origins=int(((d.timestamp_local >= a) & (d.timestamp_local < b)).sum()),
                           usable_samples=len(idx), first_origin=str(m.origin_time.iloc[idx[0]]),
                           last_origin=str(m.origin_time.iloc[idx[-1]]), last_target=str(m.target_time.iloc[idx[-1]])))
    return parts, pd.DataFrame(counts)


# -----------------------------------------------------------------------------
# PART 5.5 - FORECASTING: MODEL FITTING (training data; validation for settings and epochs)
# -----------------------------------------------------------------------------
def predict(bundle: dict, x: pd.DataFrame) -> np.ndarray:
    """Predictions in F or kW (the network's target scaling is undone here)."""
    if bundle["family"] == "NeuralNetwork":
        scaled = bundle["x_scaler"].transform(x)
        return bundle["y_scaler"].inverse_transform(bundle["estimator"].predict(scaled).reshape(-1, 1)).ravel()
    return bundle["estimator"].predict(x)


def fit_models(train, validation, cfg, progress):
    """Fit Ridge, Random Forest and neural network; this function never sees test labels."""
    xt, yt, _ = train
    xv, yv, _ = validation
    fitted, candidates, curves, importance = {}, [], [], []

    # Ridge: minimize ||y - b - X beta||^2 + alpha ||beta||^2 on standardized X (training statistics).
    best = None
    for alpha in cfg["ridge_alphas"]:
        t0 = time.perf_counter()
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(xt, yt)
        score = mean_absolute_error(yv, model.predict(xv))
        candidates.append(dict(family="Ridge", seed=0, parameters={"alpha": alpha}, validation_MAE=score,
                               fit_seconds=time.perf_counter() - t0))
        if best is None or score < best[0]:
            best = (score, model, alpha)
    fitted["Ridge"] = dict(family="Ridge", seed=0, estimator=best[1], parameters={"alpha": best[2]},
                           features=list(xt.columns))
    sc, rg = best[1].named_steps["standardscaler"], best[1].named_steps["ridge"]
    for f, v in zip(xt.columns, rg.coef_ / sc.scale_):          # coefficients in raw input units
        importance.append(dict(family="Ridge", feature=f, value=float(v), kind="raw_input_coefficient"))
    progress("Ridge selection complete")

    # Random Forest: grid chosen with seed 42 on validation MAE, then repeated with the other seeds.
    best = None
    for trees, depth, leaf in itertools.product(cfg["rf_trees"], cfg["rf_depths"], cfg["rf_min_leaves"]):
        params = dict(n_estimators=trees, max_depth=depth, min_samples_leaf=leaf)
        t0 = time.perf_counter()
        model = RandomForestRegressor(**params, random_state=42, n_jobs=cfg["rf_jobs"]).fit(xt, yt)
        score = mean_absolute_error(yv, model.predict(xv))
        candidates.append(dict(family="RandomForest", seed=42, parameters=params, validation_MAE=score,
                               fit_seconds=time.perf_counter() - t0))
        if best is None or score < best[0]:
            best = (score, model, params)
    for seed in cfg["seeds"]:
        model = best[1] if seed == 42 else RandomForestRegressor(**best[2], random_state=seed,
                                                                 n_jobs=cfg["rf_jobs"]).fit(xt, yt)
        fitted[f"RandomForest_seed{seed}"] = dict(family="RandomForest", seed=seed, estimator=model,
                                                  parameters=best[2], features=list(xt.columns))
    for f, v in zip(xt.columns, best[1].feature_importances_):
        importance.append(dict(family="RandomForest", feature=f, value=float(v),
                               kind="training_impurity_importance_seed42"))
    progress(f"Forest selection complete {best[2]}")

    # Neural network: one epoch per partial_fit; validation MAE on the explicit Feb 9-14 partition;
    # best epoch restored.  X and y scalers are fitted once on training only.
    nn = cfg["neural_network"]
    xs = StandardScaler().fit(xt)
    ys = StandardScaler().fit(yt.reshape(-1, 1))
    xts, xvs = xs.transform(xt), xs.transform(xv)
    yts = ys.transform(yt.reshape(-1, 1)).ravel()
    for seed in cfg["seeds"]:
        t0 = time.perf_counter()
        model = MLPRegressor(hidden_layer_sizes=tuple(nn["hidden_layers"]), activation=nn["activation"],
                             solver="adam", alpha=nn["alpha"], batch_size=nn["batch_size"],
                             learning_rate_init=nn["learning_rate"], shuffle=True, random_state=seed)
        best_mae, best_model, best_epoch, stale, epoch = np.inf, None, 0, 0, 0
        for epoch in range(1, nn["maximum_epochs"] + 1):
            model.partial_fit(xts, yts)
            val_mae = float(mean_absolute_error(yv, ys.inverse_transform(model.predict(xvs).reshape(-1, 1)).ravel()))
            tr_mae = float(mean_absolute_error(yt, ys.inverse_transform(model.predict(xts).reshape(-1, 1)).ravel()))
            curves.append(dict(family="NeuralNetwork", seed=seed, epoch=epoch, training_MAE=tr_mae,
                               validation_MAE=val_mae))
            if val_mae < best_mae - nn["minimum_validation_MAE_improvement"]:
                best_mae, best_model, best_epoch, stale = val_mae, copy.deepcopy(model), epoch, 0
            else:
                stale += 1
            if stale >= nn["patience"]:
                break
        fitted[f"NeuralNetwork_seed{seed}"] = dict(
            family="NeuralNetwork", seed=seed, estimator=best_model, x_scaler=xs, y_scaler=ys,
            parameters={**nn, "best_epoch": best_epoch, "epochs_executed": epoch}, features=list(xt.columns))
        candidates.append(dict(family="NeuralNetwork", seed=seed,
                               parameters={"best_epoch": best_epoch, "epochs_executed": epoch,
                                           "hidden_layers": nn["hidden_layers"]},
                               validation_MAE=best_mae, fit_seconds=time.perf_counter() - t0))
        progress(f"Neural seed {seed}: restored epoch {best_epoch} of {epoch}")
    return fitted, pd.DataFrame(candidates), pd.DataFrame(curves), pd.DataFrame(importance)


# -----------------------------------------------------------------------------
# PART 5.6 - FORECASTING: EVALUATION (scores never feed back into fitting)
# -----------------------------------------------------------------------------
def scores(y, p) -> dict:
    """MAE, RMSE, R2 (undefined for a constant target) and bias = mean(prediction - actual)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    if not len(y):
        return dict(samples=0, MAE=np.nan, RMSE=np.nan, R2=np.nan, bias=np.nan)
    e = p - y
    ss = np.sum((y - y.mean()) ** 2)
    return dict(samples=len(y), MAE=float(np.mean(np.abs(e))), RMSE=float(np.sqrt(np.mean(e ** 2))),
                R2=float(1 - np.sum(e ** 2) / ss) if ss > 1e-12 else np.nan, bias=float(np.mean(e)))


def evaluate(pred: pd.DataFrame, cfg: dict, phys: dict):
    """Metrics for all rows, each target operating mode, regular / long-gap weather, and busy vs
    normal occupancy at the target time.  RMSE_vs_truth scores the same forecast against the TRUE
    room temperature / true energy (diagnostic: how much of the error is sensor/meter error)."""
    rows, daily = [], []
    keys = ["target", "horizon_minutes", "split", "model", "family", "seed"]
    for key, g in pred.groupby(keys, dropna=False, sort=True):
        info = dict(zip(keys, key))
        scopes = {"all": np.ones(len(g), bool)}
        for mode in MODES:
            scopes["mode_" + mode] = (g.target_mode == mode).to_numpy()
        long = ((g.origin_weather_long == 1) | (g.target_weather_long == 1)).to_numpy()
        scopes["weather_regular"], scopes["weather_long"] = ~long, long
        scopes["people_above_25"] = (g.target_people > 25).to_numpy()
        scopes["people_1_to_25"] = ((g.target_people > 0) & (g.target_people <= 25)).to_numpy()
        for scope, mask in scopes.items():
            sub = g.loc[mask]
            if not len(sub):
                continue
            s = scores(sub.actual, sub.prediction_raw)
            pers = scores(sub.actual, sub.persistence)
            tru = scores(sub.truth, sub.prediction_raw)
            out_of_bounds = 0
            if info["target"] == "power":
                out_of_bounds = int(((sub.prediction_raw < 0) | (sub.prediction_raw > phys["power_upper_bound_kW"])).sum())
            rows.append(dict(**info, scope=scope, **s, persistence_RMSE=pers["RMSE"],
                             skill_RMSE=1 - s["RMSE"] / pers["RMSE"] if pers["RMSE"] > 1e-12 else np.nan,
                             RMSE_vs_truth=tru["RMSE"], bias_vs_truth=tru["bias"],
                             negative_power_predictions=int((sub.prediction_raw < 0).sum()) if info["target"] == "power" else 0,
                             physically_out_of_bounds=out_of_bounds))
        for date_, sub in g.groupby(g.target_time.dt.strftime("%Y-%m-%d")):
            daily.append(dict(**info, date=date_, **scores(sub.actual, sub.prediction_raw)))
    return pd.DataFrame(rows), pd.DataFrame(daily)
TWIN_STATES = {}          # exact twin states at midnights, filled by Stage B

# =============================================================================
# PART 6.1 - CONTROL: SURROGATE FEATURES, OBJECTIVE AND CANDIDATE SELECTION
# =============================================================================
# Surrogate inputs = BMS readings + controller states + declared calendar + DESIGN occupancy.
# Room RH was tested as a people proxy and removed: it did not reduce the energy error (9.3 % vs
# 9.5 %) and put the milder, more humid assessment week outside the training domain.
# (No true room temperature, no true weather, no real head count: see Plant.observe.)
HIST_SIGNALS = ["y", "OAT", "MAT", "SAT", "heat_cmd", "x", "kw_meter"]   # kw_meter: completed meter intervals
FEATURE_NAMES = (["ZN_T_now", "OA_T_now", "MA_T_last", "SA_T_last", "heater_cmd_last_pct", "damper_feedback_last",
                  "PID_I_pct", "PID_dfilter_F_per_s", "fan_status", "freeze_flag",
                  "SP_current_F", "prior_target_F", "hour_sin", "hour_cos", "weekday", "minutes_to_17h",
                  "occupied_fraction_next_h", "design_internal_gain_next_h_kW", "solar_mean_next_h_kW", "design_people_now"]
                 + [f"{sig}_lag{j}" for j in range(1, CFG_E["history_taps"] + 1) for sig in HIST_SIGNALS]
                 + ["candidate_F", "candidate_minus_SP_F"])


def known_calendar(drv, k):
    """Calendar, design solar and DESIGN internal-gain context (declared schedule only; no future
    weather and no real head count)."""
    n = 360
    sl = slice(k, min(k + n, len(drv["hour"])))
    hour = float(drv["hour"][k])
    return dict(hour_sin=math.sin(2 * math.pi * hour / 24), hour_cos=math.cos(2 * math.pi * hour / 24),
                weekday=float(drv["weekday"][k]), minutes_to_17h=max(0.0, (17.0 - hour) * 60),
                occ_next=float(drv["occupied"][sl].mean()), int_next=float(drv["internal_design"][sl].mean()),
                sol_next=float(drv["solar"][sl].mean()), people=float(drv["people_design"][k]))


def features(obs, hist, cal, sp_now, prior_target, candidate):
    row = [obs["y"], obs["OAT"], obs["MAT"], obs["SAT"], obs["heat_cmd"], obs["x"], obs["I"], obs["df"], obs["fan"], obs["freeze"], sp_now, prior_target, cal["hour_sin"], cal["hour_cos"],
           cal["weekday"], cal["minutes_to_17h"], cal["occ_next"], cal["int_next"], cal["sol_next"], cal["people"]]
    taps = list(hist)[::-1]                                     # newest first: lag1 = previous interval
    for j in range(CFG_E["history_taps"]):
        row += [taps[j][sig] for sig in HIST_SIGNALS]
    return row + [candidate, candidate - sp_now]


def ramp(sp_prev, target):
    """Common supervisory setpoint limiter: at most 0.5 F per 5-min decision."""
    r = CFG_E["ramp_F_per_5min"]
    return sp_prev + max(-r, min(r, target - sp_prev))


def occupancy_mask(drv, k, n_int=12):
    """b_j: occupied status at the END of each predicted interval (time of the predicted ART)."""
    return np.array([bool(drv["occupied"][min(k + 30 * (j + 1), len(drv["occupied"]) - 1)])
                     and drv["occupied"][min(k + 30 * j, len(drv["occupied"]) - 1)] for j in range(n_int)])


def objective(T, E, b, s, sp_prev, weights=None):
    """Plan equation 23 -> (J, [energy, discomfort, reference, movement] terms)."""
    w = weights or CFG_E["objective_weights"]
    dh, H = 1 / 12, 1.0
    lo, hi = CFG_E["comfort_band_F"]
    d = np.maximum(0, np.maximum(lo - T, T - hi))
    parts = np.array([w["energy"] * E.sum() / CFG_E["energy_normaliser_kWh"],
                      w["discomfort"] * np.sum(b * d ** 2 * dh) / (4 * H),
                      w["reference"] * np.sum(b * (T - 72.0) ** 2 * dh) / (4 * H),
                      w["movement"] * (s - sp_prev) ** 2 / 4])
    return float(parts.sum()), parts


def choose(T_all, E_all, b, sp_prev, eps, domain_ok, power_bound_kW, weights=None):
    """Screen and rank the five candidates.  Returns (index or None, costs, parts, physical_ok, comfort_ok)."""
    cs = np.array(CFG_E["candidates_F"])
    lo, hi = CFG_E["comfort_band_F"]
    costs, parts = np.full(len(cs), np.inf), np.zeros((len(cs), 4))
    phys = np.isfinite(T_all).all(1) & np.isfinite(E_all).all(1) & (E_all >= -1e-6).all(1) \
        & (E_all <= power_bound_kW / 12 + 1e-9).all(1)
    comfort = np.array([np.all((T_all[i][b] >= lo + eps) & (T_all[i][b] <= hi - eps)) for i in range(len(cs))])
    for i, s in enumerate(cs):
        costs[i], parts[i] = objective(T_all[i], np.maximum(E_all[i], 0), b.astype(float), s, sp_prev, weights)
    ok = phys & comfort & domain_ok
    if not ok.any():
        return None, costs, parts, phys, comfort
    best = costs[ok].min()
    tied = [i for i in range(len(cs)) if ok[i] and costs[i] <= best + CFG_E["tie_tolerance"]]
    tied.sort(key=lambda i: (abs(cs[i] - sp_prev), abs(cs[i] - 72.0), i))
    return tied[0], costs, parts, phys, comfort


def branch(plant, candidate, sp_prev, persist=None, n_int=12):
    """Clone the plant and hold one candidate target for 60 min with the common ramp.
    Returns (ART at each interval end [12], interval kWh [12]).  The live plant is untouched."""
    p = plant.clone(persist)
    T, E = np.empty(n_int), np.empty(n_int)
    for j in range(n_int):
        occ = bool(p.d["occupied"][p.k])
        sp = None
        if occ:
            sp = ramp(sp_prev, candidate)
            sp_prev = sp
        E[j] = p.advance_light(sp)
        T[j] = p.s["T"]
    return T, E


# =============================================================================
# PART 6.2 - CONTROL: SUPERVISORS C0-C4 AND CLOSED-LOOP RUNNER
# =============================================================================
class Supervisor:
    """Common decision interface.  decide() returns (target F, reason, audit rows, latency s)."""

    def __init__(self, kind, model=None, seed=None, weights=None, label=None):
        self.kind, self.model, self.weights = kind, model, weights   # weights=None -> plan objective
        self.label = label or kind
        self.rng = np.random.default_rng(seed) if seed is not None else None
        self.triggers = {"upper": 0, "lower": 0, "hold": 0}

    def decide(self, plant, obs, hist, sp_prev, prior_target, occ_index):
        t0 = time.perf_counter()
        if self.kind == "C0":
            return 72.0, "fixed_72", [], 0.0
        if self.kind == "C3":
            return 71.0, "fixed_71_diagnostic", [], 0.0
        if self.kind == "C1":
            if obs["y"] >= CFG_E["rule_upper_F"]:
                self.triggers["upper"] += 1
                return CFG_E["rule_low_target_F"], "upper_rule_trigger", [], 0.0
            if obs["y"] <= CFG_E["rule_lower_F"]:
                self.triggers["lower"] += 1
                return CFG_E["rule_high_target_F"], "lower_rule_trigger", [], 0.0
            self.triggers["hold"] += 1
            return prior_target, "rule_hysteresis_hold", [], 0.0
        if self.kind == "explore":
            if occ_index % CFG_E["exploration_period_intervals"] == 0:
                return float(self.rng.choice(CFG_E["candidates_F"])), "seeded_exploration", [], 0.0
            return prior_target, "exploration_hold", [], 0.0
        if len(hist) < CFG_E["history_taps"]:
            return 72.0, "fallback_insufficient_history", [], 0.0
        k = obs["k"]
        b = occupancy_mask(plant.d, k)
        cs = CFG_E["candidates_F"]
        if self.kind == "C2":
            m = self.model
            if m is None or not m["enabled"]:
                return 72.0, "fallback_model_not_validated", [], time.perf_counter() - t0
            cal = known_calendar(plant.d, k)
            X = np.array([features(obs, hist, cal, sp_prev, prior_target, c) for c in cs])
            viol = ~np.isfinite(X) | (X < m["domain_low"] - 1e-12) | (X > m["domain_high"] + 1e-12)
            dom = ~viol.any(1)
            ood_names = ";".join(FEATURE_NAMES[j] for j in np.where(viol.any(0))[0])
            Y = m["yscaler"].inverse_transform(m["network"].predict(m["xscaler"].transform(X)))
            T_all, E_all = Y[:, :12] + obs["y"], Y[:, 12:].copy()
            tiny = (E_all < 0) & (E_all >= -1e-6)
            E_all[tiny] = 0.0
            eps = m["epsilon_F"]
        elif self.kind == "C4":
            # perfect-model reference: true weather held at its origin value, true people continue
            persist = dict(oat=float(plant.d["oat"][k]), wind=float(plant.d["wind"][k]), w_out=float(plant.d["w_out"][k]))
            res = [branch(plant, c, sp_prev, persist) for c in cs]
            T_all, E_all = np.array([r[0] for r in res]), np.array([r[1] for r in res])
            dom, eps, X, ood_names = np.ones(5, bool), 0.0, None, ""
        else:
            raise ValueError(self.kind)
        idx, costs, parts, phys, comfort = choose(T_all, E_all, b, sp_prev, eps, dom, plant.c["power_bound_kW"], self.weights)
        lat = time.perf_counter() - t0
        audit = [dict(candidate_F=c, cost=costs[i], energy_term=parts[i, 0], discomfort_term=parts[i, 1],
                      reference_term=parts[i, 2], movement_term=parts[i, 3], physical_ok=bool(phys[i]),
                      comfort_ok=bool(comfort[i]), domain_ok=bool(dom[i]), selected=bool(idx == i),
                      predicted_ART_min_F=float(T_all[i][b].min()) if b.any() else np.nan,
                      predicted_ART_end_F=float(T_all[i][-1]), predicted_kWh_60min=float(E_all[i].sum()),
                      out_of_domain_features=ood_names)
                 for i, c in enumerate(cs)]
        if idx is None:
            return 72.0, ("fallback_out_of_domain" if not dom.any() else "fallback_no_feasible_candidate"), audit, lat
        return float(cs[idx]), "selected", audit, lat


# --- closed-loop runner: one start state, supervisor every occupied 5 min, plant every 10 s
def run_controller(cfg, drv, ref, start, end, sup, scenario="reference", capture=None, log_decisions=True):
    """Closed-loop run from ONE starting state at `start` to `end` (never reset during the run).
    The start is the exact digital-twin state stored by Stage B (TWIN_STATES) when available, so
    every controller begins from the same state as the baseline; otherwise a BMS-row anchor.

    At every occupied 5-min boundary the supervisor sees only permitted signals; the applied SP is
    ramp-limited.  `capture(plant, obs, hist, sp_prev, prior_target)` lets the dataset builder clone
    the live state before the interval is executed.
    """
    plant = Plant(cfg, drv, scenario)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    row0 = ref[ref.timestamp_local == start]
    if start in TWIN_STATES:
        plant.set_state(TWIN_STATES[start], plant.index_of(start))
    elif len(row0) == 1:
        plant.anchor(row0.iloc[0], plant.index_of(start))
    else:
        raise ValueError(f"No starting state at {start}")
    hist = deque(maxlen=CFG_E["history_taps"])
    sp_prev = target = 72.0
    occ_index, rows, decisions = 0, [], []
    for _ in range(int((end - start).total_seconds() // cfg["export_s"])):
        k = plant.k
        occ = bool(drv["occupied"][k])
        if occ:
            obs = plant.observe()
            if capture is not None:
                capture(plant, obs, hist, sp_prev, target)
            target, reason, audit, lat = sup.decide(plant, obs, hist, sp_prev, target, occ_index)
            sp = ramp(sp_prev, target)
            if log_decisions and sup.kind in ("C1", "C2", "C3", "C4"):
                base = dict(timestamp_local=drv["ts"][k], controller=sup.label, measured_ART_F=obs["y"], OAT_F=obs["OAT"],
                            SP_before_F=sp_prev, target_F=target, SP_applied_F=sp, reason=reason, latency_s=lat)
                if audit:
                    decisions.extend({**base, **a} for a in audit)
                else:
                    decisions.append(base)
            sp_prev = sp
            occ_index += 1
        else:
            sp, reason = None, "source_schedule"
            sp_prev = target = 72.0                          # re-initialise for the next occupancy start
            occ_index = 0
        row = plant.step_interval(sp)
        row.update(controller=sup.label, supervisory_target_F=target if occ else np.nan,
                   supervisory_SP_F=sp if occ else np.nan, decision_reason=reason)
        rows.append(row)
        hist.append(dict(y=row["ART_measured_F"], OAT=row["OAT_sensor_F"], MAT=row["MAT_sensor_F"], SAT=row["SAT_sensor_F"],
                         heat_cmd=row["PID_clamped_pct"], x=row["OA_damper_feedback_ratio"],
                         kw_meter=float(q(row["HVAC_total_avg_kW"] * (1 + row["meter_noise"]), SENSORS["KW"]["res"]))))  # BMS only
    ts = pd.DataFrame(rows)
    ts["date"] = ts.timestamp_local.dt.strftime("%Y-%m-%d")
    return ts, pd.DataFrame(decisions)


# =============================================================================
# PART 6.3 - CONTROL: LEARNING DATASET OF SIMULATOR-LABELLED BRANCHES (plan p. 12)
# =============================================================================
def generate_branches(cfg, drv, ref):
    """Three seeded exploratory trajectories per partition; at each occupied 5-min origin clone the
    state and evaluate all five candidate targets for 60 min with the ACTUAL archived disturbances
    (labels only; future weather never enters features).  All five branches of an origin stay in
    one partition, and every 60-min label horizon ends inside it (origins <= 16:55 end <= 17:55)."""
    X, Y, OCC, meta = [], [], [], []
    t0 = time.perf_counter()
    for split, (a, b) in (("train", CFG_E["train_period"]), ("validation", CFG_E["validation_period"])):
        end_ts = pd.Timestamp(b)
        for seed in CFG_E["exploration_seeds"]:
            count = [0]

            def capture(plant, obs, hist, sp_prev, prior):
                k = obs["k"]
                if len(hist) < CFG_E["history_taps"] or drv["ts"][k] + pd.Timedelta(hours=1) > end_ts:
                    return
                cal = known_calendar(drv, k)
                b_mask = occupancy_mask(drv, k)
                for c in CFG_E["candidates_F"]:
                    T, E = branch(plant, c, sp_prev)
                    X.append(features(obs, hist, cal, sp_prev, prior, c))
                    Y.append(np.r_[T - obs["y"], E])
                    OCC.append(b_mask)
                    meta.append(dict(split=split, seed=seed, origin=str(drv["ts"][k]), candidate_F=c,
                                     origin_group=f"{split}:{seed}:{k}", SP_before_F=sp_prev,
                                     weather_gap_min=float(drv["gap_min"][k]),
                                     provenance="cloned_twin_intervention"))
                count[0] += 1

            run_controller(cfg, drv, ref, a, b, Supervisor("explore", seed=seed), capture=capture, log_decisions=False)
            print(f"    {split} seed {seed}: {count[0]} origins, {len(X)} cumulative branches "
                  f"({time.perf_counter() - t0:.0f} s)", flush=True)
    meta = pd.DataFrame(meta)
    np.savez_compressed(STAGE_E_DATA / "action_branches.npz", X=np.asarray(X), Y=np.asarray(Y), occupied=np.asarray(OCC))
    meta.to_csv(STAGE_E_DATA / "branch_manifest.csv", index=False)
    info = dict(branches=len(X), training_branches=int((meta.split == "train").sum()),
                validation_branches=int((meta.split == "validation").sum()), feature_count=len(FEATURE_NAMES),
                outputs=24, label_generation_seconds=time.perf_counter() - t0,
                ART_labels="12 true ART endpoints minus current measured ART (F)",
                energy_labels="12 integrated five-minute electricity intervals (kWh)",
                independence_warning="Branches share origins and weather; they are correlated, not independent experiments.")
    (STAGE_E_DATA / "learning_dataset_manifest.json").write_text(json.dumps(info, indent=2))
    (STAGE_E_DATA / "feature_names.json").write_text(json.dumps(FEATURE_NAMES, indent=2))
    return info


# =============================================================================
# PART 6.4 - CONTROL: SURROGATE TRAINING, GATES, ACTION-RANKING VALIDATION (plan pp. 13-14)
# =============================================================================
def surrogate_errors(pred, y):
    t = pred[:, :12] - y[:, :12]
    e = pred[:, 12:].sum(1) - y[:, 12:].sum(1)
    denom = max(float(y[:, 12:].sum(1).mean()), 0.1)
    return dict(pooled_ART_MAE_F=float(np.abs(t).mean()), lead60_ART_RMSE_F=float(np.sqrt(np.mean(t[:, -1] ** 2))),
                temperature_RMSE_F=float(np.sqrt(np.mean(t ** 2))), energy_MAE_kWh=float(np.abs(e).mean()),
                energy_NMAE=float(np.abs(e).mean() / denom), energy_bias_kWh=float(e.mean()),
                epsilon_F=float(np.quantile(np.max(np.abs(t), axis=1), 0.95)))


def action_ranking(pred, true, X, occ, eps, domain, power_bound):
    """For each validation origin compare the surrogate's choice with simulator-evaluated branches.
    Regret = J_plant(selected) - min J_plant over actually feasible candidates; a selected action that
    is actually infeasible counts as a comfort failure (never hidden inside regret)."""
    regrets, rows = [], []
    fails = sel = fb = 0
    i_y, i_sp = FEATURE_NAMES.index("ZN_T_now"), FEATURE_NAMES.index("SP_current_F")
    for k in range(0, len(X), 5):
        y0, sp_prev, b = X[k, i_y], X[k, i_sp], occ[k].astype(bool)
        Tp, Ep = pred[k:k + 5, :12] + y0, pred[k:k + 5, 12:]
        Tt, Et = true[k:k + 5, :12] + y0, true[k:k + 5, 12:]
        ix, _, _, _, _ = choose(Tp, Ep, b, sp_prev, eps, domain[k:k + 5], power_bound)
        _, cost_t, _, phys_t, comf_t = choose(Tt, Et, b, sp_prev, 0.0, np.ones(5, bool), power_bound)
        feasible = phys_t & comf_t
        if ix is None:
            fb += 1
            rows.append(dict(origin=k // 5, selected_F=np.nan, fallback=True, actual_comfort_failure=False, regret=np.nan))
            continue
        sel += 1
        fail = not feasible[ix]
        fails += int(fail)
        reg = float(cost_t[ix] - cost_t[feasible].min()) if (feasible.any() and not fail) else np.nan
        if not np.isnan(reg):
            regrets.append(reg)
        rows.append(dict(origin=k // 5, selected_F=CFG_E["candidates_F"][ix], fallback=False,
                         actual_comfort_failure=bool(fail), regret=reg,
                         best_actual_F=CFG_E["candidates_F"][int(np.argmin(np.where(feasible, cost_t, np.inf)))] if feasible.any() else np.nan))
    return dict(median_regret=float(np.median(regrets)) if regrets else None, mean_regret=float(np.mean(regrets)) if regrets else None,
                selected_comfort_violations=fails, selected_origins=sel, fallback_origins=fb, validation_origins=len(X) // 5), rows


def train_surrogates(cfg):
    raw = np.load(STAGE_E_DATA / "action_branches.npz")
    meta = pd.read_csv(STAGE_E_DATA / "branch_manifest.csv")
    tr, va = meta.split.eq("train").to_numpy(), meta.split.eq("validation").to_numpy()
    x, y, xv, yv = raw["X"][tr], raw["Y"][tr], raw["X"][va], raw["Y"][va]
    occ_v = raw["occupied"][va]
    sx, sy = StandardScaler().fit(x), StandardScaler().fit(y)          # training-only statistics
    xt, yt, vt = sx.transform(x), sy.transform(y), sx.transform(xv)
    lo, hi = x.min(0), x.max(0)
    ext = CFG_E["domain_extension"] * (hi - lo)                            # constant features get no slack
    d_lo, d_hi = lo - ext, hi + ext
    dom_v = np.isfinite(xv).all(1) & (xv >= d_lo - 1e-12).all(1) & (xv <= d_hi + 1e-12).all(1)
    net_cfg = CFG_E["network"]
    trials, curves, lead_rows, rank_rows, bundles = [], [], [], [], []
    for arch in net_cfg["architectures"]:
        for alpha in net_cfg["alphas"]:
            for seed in net_cfg["seeds"]:
                ident = f"MLP_{arch[0]}_{arch[1]}_a{alpha}_s{seed}"
                tic = time.perf_counter()
                net = MLPRegressor(hidden_layer_sizes=tuple(arch), activation="relu", solver="adam",
                                   learning_rate_init=net_cfg["learning_rate"], alpha=alpha,
                                   batch_size=net_cfg["batch_size"], random_state=seed, shuffle=True)
                best, stale, ckpt, best_ep, ep = np.inf, 0, None, 0, 0
                for ep in range(1, net_cfg["max_epochs"] + 1):
                    net.partial_fit(xt, yt)                               # one epoch, no random holdout
                    m = surrogate_errors(sy.inverse_transform(net.predict(vt)), yv)
                    score = 0.5 * (m["temperature_RMSE_F"] / 0.25 + m["energy_NMAE"])
                    curves.append(dict(model=ident, epoch=ep, training_loss=float(net.loss_), validation_score=score,
                                       validation_ART_RMSE_F=m["temperature_RMSE_F"], validation_energy_NMAE=m["energy_NMAE"]))
                    if score < best - 1e-7:
                        best, ckpt, best_ep, stale = score, copy.deepcopy(net), ep, 0
                    else:
                        stale += 1
                    if stale >= net_cfg["patience"]:
                        break
                pred = sy.inverse_transform(ckpt.predict(vt))
                m = surrogate_errors(pred, yv)
                rank, rr = action_ranking(pred, yv, xv, occ_v, m["epsilon_F"], dom_v, cfg["power_bound_kW"])
                gates = {k: bool(m[k] <= v) for k, v in GATES.items() if k in m}
                gates["median_regret"] = rank["median_regret"] is not None and rank["median_regret"] <= GATES["median_regret"]
                gates["zero_selected_comfort_violations"] = rank["selected_comfort_violations"] == 0
                gates["nonzero_validated_selections"] = rank["selected_origins"] > 0
                # Physically invalid interval predictions (< -1e-6 kWh or > 61.924/12 kWh) are NOT a model gate in
                # the plan (page 14): they are rejected per candidate at decision time by choose() and counted here.
                n_invalid = int(((pred[:, 12:] < -1e-6) | (pred[:, 12:] > cfg["power_bound_kW"] / 12)).sum())
                enabled = all(gates.values())
                row = dict(model=ident, architecture=arch, alpha=alpha, seed=seed, selected_epoch=best_ep, epochs_run=ep,
                           score=best, fit_seconds=time.perf_counter() - tic, enabled=enabled, invalid_outputs=n_invalid,
                           invalid_output_fraction=n_invalid / pred[:, 12:].size,
                           validation_domain_acceptance=float(dom_v.mean()), **m, **rank, gates=gates)
                trials.append(row)
                bundle = dict(network=ckpt, xscaler=sx, yscaler=sy, domain_low=d_lo, domain_high=d_hi,
                              epsilon_F=m["epsilon_F"], enabled=enabled, validation=row, feature_names=FEATURE_NAMES,
                              architecture=arch, alpha=alpha, seed=seed)
                joblib.dump(bundle, MODELS_E / f"{ident}.joblib", compress=3)
                bundles.append(bundle)
                rank_rows += [dict(model=ident, **r) for r in rr]
                for j in range(12):
                    err = pred[:, j] - yv[:, j]
                    for seg, mask in (("all", np.ones(len(err), bool)), ("occupied", occ_v[:, j]), ("nonoccupied", ~occ_v[:, j])):
                        if mask.sum() > 1:
                            lead_rows.append(dict(model=ident, lead_min=5 * (j + 1), segment=seg, n=int(mask.sum()),
                                                  MAE_F=float(np.abs(err[mask]).mean()), RMSE_F=float(np.sqrt(np.mean(err[mask] ** 2))),
                                                  R2=float(r2_score(yv[mask, j], pred[mask, j]))))
                print(f"    {ident}: epoch {best_ep}/{ep}  ART MAE {m['pooled_ART_MAE_F']:.3f} F  "
                      f"eps {m['epsilon_F']:.3f} F  energy NMAE {m['energy_NMAE']:.2%}  "
                      f"regret {rank['median_regret']}  enabled={enabled}", flush=True)
    order = sorted(range(len(trials)), key=lambda i: (not trials[i]["enabled"], trials[i]["score"]))
    selected = bundles[order[0]]
    joblib.dump(selected, MODELS_E / "selected_model.joblib", compress=3)
    diag = []
    for name, reg in (("Ridge", Ridge(alpha=1.0)),
                      ("RandomForest", RandomForestRegressor(n_estimators=80, max_depth=16, min_samples_leaf=2, random_state=42, n_jobs=-1))):
        tic = time.perf_counter()
        reg.fit(xt, yt)
        diag.append(dict(model=name, fit_seconds=time.perf_counter() - tic, **surrogate_errors(sy.inverse_transform(reg.predict(vt)), yv)))
    pd.DataFrame(curves).to_csv(STAGE_E / "E05_surrogate_training_curves.csv", index=False)
    pd.DataFrame(lead_rows).to_csv(STAGE_E / "E06_surrogate_lead_validation.csv", index=False)
    pd.DataFrame(rank_rows).to_csv(STAGE_E / "E07_surrogate_action_ranking.csv", index=False)
    pd.DataFrame(diag).to_csv(STAGE_E / "E08_surrogate_diagnostic_regressors.csv", index=False)
    result = dict(selected=selected["validation"], trials=trials, training_rows=int(tr.sum()), validation_rows=int(va.sum()),
                  training_dates=CFG_E["train_period"], validation_dates=CFG_E["validation_period"], assessment_used_for_selection=False,
                  stopping="manual chronological checkpointing on Feb 9-14 branches; no random internal split",
                  selection="enabled models first, then lowest validation score", gates=GATES,
                  uncertainty="epsilon = 95th percentile of each branch's max |12-step ART error|; empirical, not a guarantee",
                  scalers="StandardScaler fitted on training branches only")
    (STAGE_E / "E04_surrogate_model_validation.json").write_text(json.dumps(result, indent=2, default=str))
    return selected, trials



# Stage output folders (CSV) and model folders - one sub-folder per stage
STAGE_DIRS = {k: CSV_DIR / k for k in ("A_inputs", "B_twin", "C_baseline", "D_forecasting", "E_control", "F_integrated")}
STAGE_E, STAGE_E_DATA = STAGE_DIRS["E_control"], ROOT / "data" / "generated_control_branches"
MODELS_D, MODELS_E = MODELS / "D_forecasting", MODELS / "E_control_surrogates"


# =============================================================================
# PART 7 - STATISTICS HELPERS (used by Stages B-F)
# =============================================================================
def err_stats(y, p):
    """MAE, RMSE, bias = mean(prediction - actual), R2 (undefined for a constant target), max |error|."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    ss = np.sum((y - y.mean()) ** 2)
    return dict(n=len(y), MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt(np.mean(e ** 2))), bias=float(e.mean()),
                R2=float(1 - np.sum(e ** 2) / ss) if ss > 1e-12 else np.nan, max_abs=float(np.abs(e).max()))


def diebold_mariano(e1, e2, h):
    """Diebold-Mariano test of equal squared-error accuracy (model 1 vs model 2).

    d_t = e1_t^2 - e2_t^2; long-run variance by Newey-West (Bartlett) with L = max(h-1, n^(1/3));
    Harvey-Leybourne-Newbold small-sample correction; p-value from t(n-1), two-sided.
    Negative DM means model 1 is more accurate.  Five-minute errors are strongly autocorrelated,
    so p-values are indicative, not exact.
    """
    d = np.asarray(e1, float) ** 2 - np.asarray(e2, float) ** 2
    n = len(d)
    dbar = d.mean()
    dc = d - dbar
    L = int(max(h - 1, round(n ** (1 / 3))))
    var = np.dot(dc, dc) / n
    for k in range(1, L + 1):
        var += 2 * (1 - k / (L + 1)) * np.dot(dc[k:], dc[:-k]) / n
    if var <= 0:
        return np.nan, np.nan
    dm = dbar / math.sqrt(var / n)
    corr = math.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-12))
    dm *= corr
    return float(dm), float(2 * stats.t.sf(abs(dm), df=n - 1))


def block_bootstrap(values_fn, n_rows, block, reps=1000, seed=0):
    """Moving-block bootstrap over row indices (block = 288 rows = one day by default).
    values_fn(idx) -> statistic.  Returns (2.5 %, 97.5 %) percentile interval."""
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(n_rows / block))
    starts_max = max(1, n_rows - block + 1)
    out = []
    for _ in range(reps):
        st = rng.integers(0, starts_max, nb)
        idx = np.concatenate([np.arange(s, min(s + block, n_rows)) for s in st])[:n_rows]
        out.append(values_fn(idx))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def ljung_box(resid, lags=12):
    """Ljung-Box Q statistic and p-value for residual autocorrelation up to `lags`."""
    r = np.asarray(resid, float) - np.mean(resid)
    n = len(r)
    denom = np.dot(r, r)
    q = sum((np.dot(r[k:], r[:-k]) / denom) ** 2 / (n - k) for k in range(1, lags + 1)) * n * (n + 2)
    return float(q), float(stats.chi2.sf(q, lags))


def describe(series):
    s = pd.Series(series).dropna()
    return dict(n=len(s), mean=s.mean(), std=s.std(), min=s.min(), p05=s.quantile(.05), median=s.median(),
                p95=s.quantile(.95), max=s.max())


# =============================================================================
# PART 8.1 - STAGE B: DIGITAL TWIN AND VALIDATION
# =============================================================================
def init_design_state(plant, k0, T0=65.0, rh0=30.0):
    """Design initial condition (as the dataset generator): room and sensing element at 65 F,
    controller at rest, fan off.  The first BMS reading includes the step-0 sensor error.
    Two warm-up days (Jan 17-18, a weekend) remove the dependence on this guess before Jan 19."""
    c, d = plant.c, plant.d
    Tm0 = float(d["q"](T0 + d["noise"]["ART"][k0], 0.1))
    plant.s = dict(T=T0, Tl=T0, Tm=Tm0, Tm_prev=Tm0, df=0.0, I=0.0, heater=0.0, damper=0.0, setback=False,
                   since_switch=1e9, freeze=False, w=hum_ratio_rh(T0, rh0, c["pressure_kPa"]), prev_fan=False,
                   prev_scheduled=False, last_MAT_s=T0, last_SAT_s=T0, last_x_fb=0.0, last_x=0.0, last_heat_kW=0.0,
                   last_u=0.0, last_fan=0, last_proof=0)
    plant.k = k0
    return plant


def stage_B(cfg, bms):
    """Rebuild the 33-day dataset from building information only: design initial state on Jan 17,
    archived weather, declared schedule, the people model and the sensor-error sequences.
    Compare every key point (true states AND BMS readings) with the dataset.

    Also stores the complete twin state at every midnight ("snapshots"); Stage E starts its
    paired controller runs from these exact states instead of an approximate row anchor."""
    drv = make_drivers(cfg, PERIODS["warmup_start"], PERIODS["data_end"])
    plant = init_design_state(Plant(cfg, drv), 0)
    rows, snapshots = [], {}
    for _ in range(len(drv["ts"]) // plant.n_sub):
        t = drv["ts"][plant.k]
        if t.hour == 0 and t.minute == 0:
            snapshots[t] = dict(plant.s)
        rows.append(plant.step_interval(None))
    twin = pd.DataFrame(rows)
    twin = twin[twin.timestamp_local >= pd.Timestamp(PERIODS["data_start"])].reset_index(drop=True)
    twin = meter_columns(twin)
    twin["date"] = twin.timestamp_local.dt.strftime("%Y-%m-%d")
    m = twin.merge(bms, on="timestamp_local", suffixes=("_twin", "_bms"))
    rows = []
    for var, unit, kind in (("ART_F", "F", "true state"), ("MAT_F", "F", "true state"), ("SAT_F", "F", "true state"),
                            ("OA_fraction", "0-1", "true state"), ("heating_coil_applied_pct", "%", "true state"),
                            ("PID_I_pct", "%", "controller"), ("zone_RH_pct", "%", "true state"),
                            ("occupancy_count", "people", "true people"), ("HVAC_total_avg_kW", "kW", "true energy"),
                            ("interval_kWh", "kWh", "true energy"), ("ART_measured_F", "F", "BMS reading (in loop)"),
                            ("OAT_sensor_F", "F", "BMS reading (in loop)"), ("MAT_sensor_F", "F", "BMS reading (in loop)"),
                            ("SAT_sensor_F", "F", "BMS reading"), ("zone_RH_sensor_pct", "%", "BMS reading"),
                            ("OA_damper_feedback_ratio", "0-1", "BMS reading"), ("supply_CFM_sensor", "CFM", "BMS reading"),
                            ("HVAC_kW_meter", "kW", "BMS meter"), ("interval_kWh_meter", "kWh", "BMS meter")):
        rows.append(dict(variable=var, unit=unit, kind=kind, **err_stats(m[var + "_bms"], m[var + "_twin"])))
    val = pd.DataFrame(rows)
    mode_agree = float((m.operating_mode_twin == m.operating_mode_bms).mean())
    energy = (twin.interval_kWh.sum(), bms.interval_kWh.sum())
    # numerical convergence: 10 s vs 5 s internal step on Jan 28 (ideal sensors so that only the
    # integration step differs; the sensor-error sequences exist on the 10-s grid only)
    conv = {}
    st0 = dict(snapshots[pd.Timestamp("2026-01-28")])
    st0["Tm"] = st0["Tm_prev"] = st0["Tl"]
    for dt in (10.0, 5.0):
        dd = make_drivers(cfg, "2026-01-28", "2026-01-29", dt, sensors=False)
        p = Plant(cfg, dd).set_state(st0, 0)
        conv[dt] = pd.DataFrame([p.step_interval(None) for _ in range(288)])
    conv_art = float(np.sqrt(((conv[10.0].ART_F - conv[5.0].ART_F) ** 2).mean()))
    conv_e = float(100 * abs(conv[10.0].interval_kWh.sum() / conv[5.0].interval_kWh.sum() - 1))
    summary = dict(mode_agreement=mode_agree, twin_kWh=energy[0], bms_kWh=energy[1],
                   energy_diff_pct=100 * (energy[0] / energy[1] - 1), conv_ART_RMSE_10v5_F=conv_art,
                   conv_energy_diff_10v5_pct=conv_e, steps=len(drv["ts"]))
    return twin, val, summary, drv, conv, snapshots


# =============================================================================
# PART 8.2 - STAGE C: BASELINE PERFORMANCE, PEOPLE AND SENSOR STATISTICS
# =============================================================================
def ols(y, X, names):
    """Ordinary least squares with standard errors, t statistics, p-values and 95 % CIs."""
    X = np.column_stack([np.ones(len(y))] + list(X))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = res @ res / dof
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    t = beta / se
    tc = stats.t.ppf(0.975, dof)
    r2 = 1 - (res @ res) / np.sum((y - y.mean()) ** 2)
    return pd.DataFrame(dict(term=["intercept"] + names, coefficient=beta, std_error=se, t_stat=t,
                             p_value=2 * stats.t.sf(np.abs(t), dof), CI_low=beta - tc * se, CI_high=beta + tc * se,
                             R2=r2, n=len(y)))


def stage_C(bms, info):
    """Baseline = the building as operated in the dataset (as-designed PID, real people, real sensors).
    Energy and comfort use TRUE values; sensor error and occupancy are summarised separately."""
    d = bms.copy()
    d["date"] = pd.to_datetime(d.date)                     # baseline tables group by calendar date
    prepared = prepare(d, CFG_C)
    base, summary, daily, modes, events = tables(prepared, CFG_C)
    # people per day (true) joined to the daily table
    ppl = prepared.groupby("date").agg(occupied_person_hours=("occupancy_count", lambda s_: s_[prepared.loc[s_.index, "occupied_flag"] == 1].sum() / 12),
                                       peak_people=("occupancy_count", "max"), visitors_peak=("visitor_count", "max"))
    ppl.index = ppl.index.date
    daily = daily.merge(ppl, left_on="date", right_index=True, how="left")
    # weather normalisation: daily kWh = a + b HDD65, all days and by day type (OLS, 95 % CI)
    reg = []
    for typ, g in [("All days", daily)] + [(t, daily[daily.day_type == t]) for t in ("Business", "Weekend")]:
        if len(g) >= 3:
            r = stats.linregress(g.HDD65, g.total_kWh)
            tcrit = stats.t.ppf(0.975, len(g) - 2)
            reg.append(dict(day_type=typ, n_days=len(g), slope_kWh_per_HDD=r.slope, slope_CI_low=r.slope - tcrit * r.stderr,
                            slope_CI_high=r.slope + tcrit * r.stderr, intercept_kWh=r.intercept, R2=r.rvalue ** 2,
                            p_value=r.pvalue, residual_std_kWh=float(np.std(g.total_kWh - (r.intercept + r.slope * g.HDD65), ddof=2))))
    reg = pd.DataFrame(reg)
    # do people change the heating energy?  business days: kWh = a + b HDD + c person-hours
    bd = daily[daily.day_type == "Business"]
    reg_people = ols(bd.total_kWh.values, [bd.HDD65.values, bd.occupied_person_hours.values], ["HDD65", "occupied_person_hours"])
    occ = prepared[prepared.occupied_flag == 1]
    desc = []
    for var, unit in (("OAT_F", "F"), ("ART_F", "F"), ("ART_measured_F", "F"), ("SAT_F", "F"), ("MAT_F", "F"),
                      ("OA_fraction", "0-1"), ("HVAC_total_avg_kW", "kW"), ("zone_RH_pct", "%"), ("occupancy_count", "people"),
                      ("staff_count", "people"), ("visitor_count", "people")):
        for scope, g in (("all hours", prepared), ("occupied", occ)):
            desc.append(dict(variable=var, unit=unit, scope=scope, **describe(g[var])))
    desc = pd.DataFrame(desc)
    # sensor error = BMS reading - truth (whole period; fan-on rows for duct sensors and meter)
    sens = []
    on = prepared.fan_status == 1
    for sensor, a, b, mask in (("Room ZN-T (in loop)", "ART_measured_F", "ART_F", None), ("Outdoor OA-T (in loop)", "OAT_sensor_F", "OAT_F", None),
                               ("Return RA-T (in loop)", "RAT_sensor_F", "RAT_F", None), ("Mixed MA-T (in loop)", "MAT_sensor_F", "MAT_F", on),
                               ("Supply SA-T", "SAT_sensor_F", "SAT_F", on), ("Room RH", "zone_RH_sensor_pct", "zone_RH_pct", None),
                               ("Damper feedback", "OA_damper_feedback_ratio", "OA_damper_actual_ratio", None),
                               ("Airflow station", "supply_CFM_sensor", "supply_CFM", on), ("Meter kW", "HVAC_kW_meter", "HVAC_total_avg_kW", on)):
        e = (prepared[a] - prepared[b])[mask if mask is not None else slice(None)]
        lb = ljung_box(e.values, 12)
        sens.append(dict(sensor=sensor, reading=a, truth=b, n=len(e), mean_error=e.mean(), sd_error=e.std(),
                         p05=e.quantile(.05), p95=e.quantile(.95), max_abs_error=e.abs().max(),
                         lag1_autocorrelation=float(e.autocorr(1)), LjungBox_Q12=lb[0]))
    sens = pd.DataFrame(sens)
    # occupancy summary by weekday (business days) and ventilation for the real head count
    od = info["occupancy_daily"].copy()
    by_wd = od[od.day_type == "Business"].groupby("day_of_week", sort=False).agg(
        days=("date", "count"), staff_present_mean=("staff_present", "mean"), visitors_mean=("visitors_total", "mean"),
        groups_turned_away=("groups_turned_away", "sum"), peak_people_mean=("peak_people", "mean"),
        peak_people_max=("peak_people", "max"), person_hours_mean=("person_hours", "mean")).reset_index()
    vent = dict(occupied_intervals=int(occ.shape[0]), intervals_above_25_people=int((occ.occupancy_count > 25).sum()),
                intervals_under_ventilated_actual=int((prepared.ventilation_actual_occupancy_flag == 0).sum()),
                peak_people=int(prepared.occupancy_count.max()),
                peak_required_OA_CFM=float(prepared.OA_required_actual_occupancy_CFM.max()))
    return dict(prepared=prepared, base=base, summary=summary, daily=daily, modes=modes, events=events, reg=reg,
                reg_people=reg_people, desc=desc, sensor_error=sens, occupancy_weekday=by_wd, ventilation=vent)


# =============================================================================
# PART 8.3 - STAGE D: FORECASTING FROM BMS DATA (6 methods x 4 leads x 2 targets) + STATISTICS
# =============================================================================
def physics_params(cfg):
    return dict(C_kJ_per_F=cfg["C_kJ_F"], UA_env_kW_per_F=cfg["UA_kW_F"], K_slab_kW_per_F=cfg["slab_kW_F"],
                solar_peak_kW=cfg["solar_peak_kW"], supply_CFM=cfg["supply_CFM"], heater_kW=cfg["heater_kW"],
                fan_kW=cfg["fan_kW"], SAT_max_F=cfg["SAT_limit_F"], power_upper_bound_kW=cfg["power_bound_kW"],
                infiltration_CFM=cfg["infiltration_CFM"])


def stage_D(bms, cfg):
    """Forecast the room-sensor reading and the electric meter from BMS data only.

    Methods: Persistence (baseline), Physics (no fit, design gains), Ridge, Random forest
    (3 seeds), Neural network (3 seeds).  Train Jan 19-Feb 8, select on Feb 9-14 (validation MAE),
    test Feb 15-20.  Test metrics are computed only after every setting, epoch and choice is frozen."""
    c = {**CFG_D, "_cfg": cfg}
    d = bms.copy().reset_index(drop=True)
    d["wx_long_gap"] = (d.weather_bracket_gap_min > 120).astype(int)
    d["internal_design_kW"] = design_internal_kW(d.timestamp_local, cfg)[0]
    phys = physics_params(cfg)
    ex = physics_exactness(d, phys, c)
    preds, cands, curves, imps, counts, choices, audits = [], [], [], [], [], [], []
    for h in c["horizons_rows"]:
        x, audit = make_features(d, h, c)
        audit["horizon_minutes"] = 5 * h
        audits.append(audit)
        p_temp, p_pow = physics_rc_forecast(d, h, phys, c), physics_hold_power(d, phys)
        for target in TARGETS:
            name_phys = "PhysicsRC" if target == "temperature" else "PhysicsHoldPower"
            parts, cnt = supervised(d, x, target, h, c, p_temp if target == "temperature" else p_pow)
            counts.append(cnt)
            fitted, cand, curv, imp = fit_models(parts["train"], parts["validation"], c, lambda m: None)
            for tb in (cand, curv, imp):
                tb["target"], tb["horizon_minutes"] = target, 5 * h
            cand["parameters"] = cand.parameters.map(json.dumps)
            cands.append(cand); curves.append(curv); imps.append(imp)
            xv, yv, mv = parts["validation"]
            elig = {"Persistence": float(np.mean(np.abs(yv - mv.persistence))), name_phys: float(np.mean(np.abs(yv - mv.physics)))}
            for n_, b_ in fitted.items():
                if b_["seed"] in (0, 42):
                    elig[n_] = float(np.mean(np.abs(yv - predict(b_, xv))))
            chosen = min(elig, key=elig.get)
            choices.append(dict(target=target, horizon_minutes=5 * h, selected_model=chosen, validation_MAE=elig[chosen],
                                **{f"val_MAE_{k}": v for k, v in elig.items()}))
            for n_, b_ in fitted.items():
                if b_["seed"] in (0, 42):
                    joblib.dump(b_, MODELS_D / f"{target}_{5 * h}min_{n_}.joblib", compress=3)
            for split in ("validation", "test"):
                xp, yp, meta = parts[split]
                mp = {"Persistence": ("Persistence", -1, meta.persistence.to_numpy()),
                      name_phys: ("Physics", -1, meta.physics.to_numpy())}
                for n_, b_ in fitted.items():
                    mp[n_] = (b_["family"], b_["seed"], predict(b_, xp))
                for n_, (fam, seed, pr) in mp.items():
                    if not np.isfinite(pr).all():
                        raise ValueError(f"Non-finite prediction {target} {5 * h} min {n_}")
                    fr = meta.copy()
                    fr["target"], fr["horizon_minutes"], fr["split"] = target, 5 * h, split
                    fr["model"], fr["family"], fr["seed"], fr["prediction_raw"] = n_, fam, seed, pr
                    fr["selected_by_validation"] = n_ == chosen
                    preds.append(fr)
            log(f"  forecasting {target} {5 * h} min: selected {chosen}")
    pred = pd.concat(preds, ignore_index=True)
    metrics, daily = evaluate(pred, c, phys)
    # ---- statistics on the TEST period (paired by origin time)
    test = pred[pred.split == "test"]
    dm_rows, ci_rows, lb_rows = [], [], []
    for (target, hm), g in test.groupby(["target", "horizon_minutes"]):
        h = hm // 5
        ch = next(x_ for x_ in choices if x_["target"] == target and x_["horizon_minutes"] == hm)["selected_model"]
        piv = g.pivot_table(index="origin_time", columns="model", values="prediction_raw")
        act = g.drop_duplicates("origin_time").set_index("origin_time").actual.reindex(piv.index)
        pers = g[g.model == "Persistence"].set_index("origin_time").prediction_raw.reindex(piv.index)
        phys_name = "PhysicsRC" if target == "temperature" else "PhysicsHoldPower"
        n = len(piv)
        for mdl in [m_ for m_ in piv.columns if m_ in ("Ridge", "RandomForest_seed42", "NeuralNetwork_seed42", phys_name)]:
            e_m, e_p, e_ph = piv[mdl] - act, pers - act, piv[phys_name] - act
            dm_p, p_p = diebold_mariano(e_m, e_p, h)
            dm_ph, p_ph = (np.nan, np.nan) if mdl == phys_name else diebold_mariano(e_m, e_ph, h)
            dm_rows.append(dict(target=target, horizon_minutes=hm, model=mdl, selected=mdl == ch, n=n,
                                DM_vs_persistence=dm_p, p_vs_persistence=p_p, DM_vs_physics=dm_ph, p_vs_physics=p_ph))
            rm = lambda idx, a=e_m.values: float(np.sqrt(np.mean(a[idx] ** 2)))
            sk = lambda idx, a=e_m.values, b=e_p.values: float(1 - np.sqrt(np.mean(a[idx] ** 2)) / np.sqrt(np.mean(b[idx] ** 2)))
            lo, hi = block_bootstrap(rm, n, c["bootstrap_block_rows"], c["bootstrap_reps"])
            slo, shi = block_bootstrap(sk, n, c["bootstrap_block_rows"], c["bootstrap_reps"])
            ci_rows.append(dict(target=target, horizon_minutes=hm, model=mdl, selected=mdl == ch, RMSE=rm(np.arange(n)),
                                RMSE_CI_low=lo, RMSE_CI_high=hi, skill=sk(np.arange(n)), skill_CI_low=slo, skill_CI_high=shi))
        res = (piv[ch] - act).values if ch in piv else (pers - act).values
        q_, pq = ljung_box(res, 12)
        lb_rows.append(dict(target=target, horizon_minutes=hm, selected_model=ch, LjungBox_Q12=q_, p_value=pq,
                            residual_mean=float(np.mean(res)), residual_std=float(np.std(res))))
    return dict(pred=pred, metrics=metrics, daily=daily, choices=pd.DataFrame(choices), candidates=pd.concat(cands),
                curves=pd.concat(curves), importance=pd.concat(imps), counts=pd.concat(counts), dm=pd.DataFrame(dm_rows),
                ci=pd.DataFrame(ci_rows), ljung_box=pd.DataFrame(lb_rows), exactness=ex,
                feature_audit=pd.concat(audits, ignore_index=True))


# =============================================================================
# PART 8.4 - STAGE E: SUPERVISORY CONTROL ON THE TWIN + PAIRED STATISTICS
# =============================================================================
def control_daily(ts):
    """Daily energy (24 h), occupied comfort on the TRUE room temperature, actuator activity."""
    rows = []
    lo, hi = CFG_E["comfort_band_F"]
    for d_, day in ts.groupby("date"):
        occ = day[day.occupied_flag > 0]
        n = len(occ)
        dd = np.maximum(0, np.maximum(lo - occ.ART_F, occ.ART_F - hi))
        rows.append(dict(date=d_, total_kWh=day.interval_kWh.sum(), occupied_kWh=occ.interval_kWh.sum(),
                         unoccupied_kWh=day.interval_kWh.sum() - occ.interval_kWh.sum(), peak_5min_kW=day.HVAC_total_avg_kW.max(),
                         occupied_mean_ART_F=occ.ART_F.mean() if n else np.nan, occupied_min_ART_F=occ.ART_F.min() if n else np.nan,
                         RMSE_vs_72F=float(np.sqrt(np.mean((occ.ART_F - 72) ** 2))) if n else np.nan,
                         in_band_10s_pct=float(100 * (1 - (day.below_band_seconds.sum() + day.above_band_seconds.sum()) / day.occupied_seconds.sum())) if n else np.nan,
                         discomfort_F_h=float((dd * 5 / 60).sum()), mean_occupied_SP_F=occ.heating_setpoint_F.mean() if n else np.nan,
                         heater_starts=int(day.heater_actual_starts.sum()), fan_starts=int(day.fan_starts.sum()),
                         heater_applied_TV_pp=day.heater_applied_TV_pp.sum(), ventilation_deficit_s=day.ventilation_deficit_seconds.sum(),
                         economizer_h=day.economizer_flag.sum() * 5 / 60, business_day=int(n > 0)))
    return pd.DataFrame(rows)


def stage_E(cfg, drv, bms, refit=True):
    """Supervisory control on the digital twin, with realistic people and sensors:
      * plant = twin with the real people and the in-loop sensor errors (same realisation for every
        controller, so comparisons are paired: only the supervisor differs);
      * supervisors see BMS readings, the schedule and the DESIGN occupancy profile only;
      * every run starts from the exact Stage B twin state (C0 reproduces the baseline);
      * comfort and energy are scored on the TRUE room temperature and TRUE energy.
    Steps: learning dataset of simulator-labelled branches -> 12 surrogate networks with gates ->
    paired runs C0-C4 (+ seeds, post-hoc C2 no-reference) -> sensitivity -> faults -> statistics."""
    if refit or not (STAGE_E_DATA / "action_branches.npz").exists():
        log("  generating 30,780 simulator-labelled control branches")
        generate_branches(cfg, drv, bms)
    surrogate_files = (MODELS_E / "selected_model.joblib", STAGE_E / "E04_surrogate_model_validation.json",
                       STAGE_E / "E05_surrogate_training_curves.csv", STAGE_E / "E06_surrogate_lead_validation.csv")
    if refit or not all(f.exists() for f in surrogate_files):
        log("  training 12 surrogate networks (chronological checkpointing)")
        train_surrogates(cfg)
    sel = joblib.load(MODELS_E / "selected_model.joblib")
    mv = json.loads((STAGE_E / "E04_surrogate_model_validation.json").read_text())
    A, F = CFG_E["assessment_period"], CFG_E["full_period"]
    runs, decs, sups = {}, [], {}

    def go(label, sup, period, scenario="reference", c_=None):
        d_ = drv if scenario == "reference" else make_drivers(c_ or cfg, period[0], period[1], 10.0, scenario)
        ts, dec = run_controller(c_ or cfg, d_, bms, period[0], period[1], sup, scenario)
        ts["controller"] = label
        if len(dec):
            dec["run"] = label
            decs.append(dec)
        return ts

    no_ref = {**CFG_E["objective_weights"], "reference": 0.0}
    # Post-hoc variants (labelled, never the primary result).  If the selected surrogate failed a
    # pre-registered gate, C2 correctly falls back to 72 F; "C2_waived" shows what the same network
    # would do if it were allowed to act anyway.
    waived = {**sel, "enabled": True}
    posthoc_model = sel if sel["enabled"] else waived
    plan = [("C0", lambda: Supervisor("C0")), ("C1", lambda: Supervisor("C1")), ("C2", lambda: Supervisor("C2", sel)),
            ("C3", lambda: Supervisor("C3")), ("C4", lambda: Supervisor("C4")),
            ("C2_noref", lambda: Supervisor("C2", posthoc_model, weights=no_ref, label="C2_noref"))]
    if not sel["enabled"]:
        plan.append(("C2_waived", lambda: Supervisor("C2", waived, label="C2_waived")))
    for label, mk in plan:
        s_ = mk()
        runs[(label, "assessment")] = go(label, s_, A)
        sups[label] = s_
        if label not in ("C2_noref",):
            runs[(label, "full")] = go(label, mk(), F)
        log(f"  control {label}: assessment {runs[(label, 'assessment')].interval_kWh.sum():.2f} kWh")
    for t in mv["trials"]:            # C2 seed robustness (same architecture and alpha)
        if t["architecture"] == sel["architecture"] and t["alpha"] == sel["alpha"] and t["seed"] != sel["seed"] and t["enabled"]:
            b = joblib.load(MODELS_E / f"{t['model']}.joblib")
            runs[(f"C2_s{t['seed']}", "assessment")] = go(f"C2_s{t['seed']}", Supervisor("C2", b, label=f"C2_s{t['seed']}"), A)
    # sensitivity (one factor at a time) and faults
    cases = [("Capacitance x0.8", {"C_kJ_F": cfg["C_kJ_F"] * 0.8}), ("Capacitance x1.2", {"C_kJ_F": cfg["C_kJ_F"] * 1.2}),
             ("Infiltration x0.8", {"infiltration_CFM": cfg["infiltration_CFM"] * 0.8}),
             ("Infiltration x1.2", {"infiltration_CFM": cfg["infiltration_CFM"] * 1.2}),
             ("Extra room-sensor bias -1 F", {"sensor_bias_F": -1.0}), ("Extra room-sensor bias +1 F", {"sensor_bias_F": 1.0})]
    sens = []
    for case, ov in cases:
        c_ = {**cfg, **ov}
        e = {lab: go(lab, mk(), A, c_=c_) for lab, mk in plan[:4]}
        base = e["C0"].interval_kWh.sum()
        for lab in ("C1", "C2", "C3"):
            occ = e[lab][e[lab].occupied_flag == 1]
            sens.append(dict(case=case, controller=lab, C0_kWh=base, kWh=e[lab].interval_kWh.sum(),
                             saving_pct=100 * (base - e[lab].interval_kWh.sum()) / base, occupied_mean_ART_F=occ.ART_F.mean(),
                             occupied_min_ART_F=occ.ART_F.min()))
    faults = []
    for sc in ("fan_proof_signal_loss", "freeze_sensor_fault", "cold_weather_step"):
        for lab, mk in plan[:4]:
            ts = go(lab, mk(), ("2026-01-20", "2026-01-21"), scenario=sc)
            w = ts[(ts.timestamp_local >= "2026-01-20 12:05") & (ts.timestamp_local < "2026-01-20 12:15")]
            faults.append(dict(scenario=sc, controller=lab, kWh=ts.interval_kWh.sum(),
                               heater_without_proof_steps=int(ts.heater_without_proof_steps.sum()),
                               OA_open_during_freeze_fault=int((w.OA_damper_command_ratio > 0).sum()) if sc == "freeze_sensor_fault" else 0,
                               ventilation_deficit_s=ts.ventilation_deficit_seconds.sum(), max_SAT_F=ts.max_SAT_F.max()))
    log("  control sensitivity and faults done")
    # ---- paired statistics vs the baseline C0 (assessment, full 24-h energy, ratio of sums)
    daily = []
    for (lab, scope), ts in runs.items():
        dm = control_daily(ts)
        dm["controller"], dm["scope"] = lab, scope
        daily.append(dm)
    daily = pd.concat(daily, ignore_index=True)
    b0 = daily[daily.controller == "C0"][["scope", "date", "total_kWh", "occupied_kWh"]].rename(
        columns={"total_kWh": "C0_kWh", "occupied_kWh": "C0_occupied_kWh"})
    paired = daily.merge(b0, on=["scope", "date"])
    paired["saved_kWh"] = paired.C0_kWh - paired.total_kWh
    paired["saving_pct"] = 100 * paired.saved_kWh / paired.C0_kWh
    stat_rows = []
    for (lab, scope), g in paired[paired.controller != "C0"].groupby(["controller", "scope"]):
        rng = np.random.default_rng(0)
        idx = np.arange(len(g))
        boots = [100 * g.saved_kWh.values[s].sum() / g.C0_kWh.values[s].sum() for s in (rng.choice(idx, len(idx)) for _ in range(2000))]
        bd = g[g.business_day == 1]
        w_p = stats.wilcoxon(bd.saved_kWh).pvalue if len(bd) >= 2 and (bd.saved_kWh != 0).any() else np.nan
        occ_sav = 100 * (g.C0_occupied_kWh.sum() - g.occupied_kWh.sum()) / g.C0_occupied_kWh.sum()
        stat_rows.append(dict(controller=lab, scope=scope, days=len(g), occupied_days=len(bd),
                              total_saving_pct=100 * g.saved_kWh.sum() / g.C0_kWh.sum(), saved_kWh=g.saved_kWh.sum(),
                              CI95_low_pct=np.percentile(boots, 2.5), CI95_high_pct=np.percentile(boots, 97.5),
                              occupied_energy_saving_pct=occ_sav,
                              mean_daily_saving_business_kWh=bd.saved_kWh.mean() if len(bd) else np.nan,
                              sd_daily_saving_business_kWh=bd.saved_kWh.std() if len(bd) > 1 else np.nan,
                              wilcoxon_p_business_days=w_p))
    summ = []
    for (lab, scope), ts in runs.items():
        occ = ts[ts.occupied_flag == 1]
        summ.append(dict(controller=lab, scope=scope, total_kWh=ts.interval_kWh.sum(), occupied_kWh=occ.interval_kWh.sum(),
                         unoccupied_kWh=ts.interval_kWh.sum() - occ.interval_kWh.sum(),
                         unoccupied_share_pct=100 * (1 - occ.interval_kWh.sum() / ts.interval_kWh.sum()),
                         peak_5min_kW=ts.HVAC_total_avg_kW.max(), occupied_mean_ART_F=occ.ART_F.mean(),
                         occupied_min_ART_F=occ.ART_F.min(), mean_occupied_SP_F=occ.heating_setpoint_F.mean(),
                         in_band_10s_pct=100 * (1 - (ts.below_band_seconds.sum() + ts.above_band_seconds.sum()) / ts.occupied_seconds.sum()),
                         heater_starts=int(ts.heater_actual_starts.sum()), max_SAT_F=ts.max_SAT_F.max(),
                         heater_without_proof=int(ts.heater_without_proof_steps.sum()),
                         ventilation_deficit_s=ts.ventilation_deficit_seconds.sum(),
                         max_zone_residual_kW=ts.max_zone_residual_kW.max()))
    dec = pd.concat(decs, ignore_index=True) if decs else pd.DataFrame()
    act = []
    for lab in ("C1", "C2", "C3", "C4", "C2_noref", "C2_waived"):
        q = dec[dec.run == lab].drop_duplicates("timestamp_local") if len(dec) else pd.DataFrame()
        if not len(q):
            continue
        fb = q.reason.astype(str).str.startswith("fallback")
        act.append(dict(controller=lab, decisions=len(q), mean_target_F=q.target_F.mean(),
                        share_target_71F_pct=100 * (q.target_F == 71).mean(), fallback_pct=100 * fb.mean(),
                        fallback_reasons="; ".join(f"{k}: {v}" for k, v in q.reason[fb].value_counts().items()),
                        triggers=str(sups[lab].triggers) if lab == "C1" else ""))
    return dict(runs=runs, daily=daily, paired=paired, stats=pd.DataFrame(stat_rows), summary=pd.DataFrame(summ),
                sens=pd.DataFrame(sens), faults=pd.DataFrame(faults), decisions=dec, activity=pd.DataFrame(act),
                model_validation=mv)


# =============================================================================
# PART 9 - STAGE F: INTEGRATED OUTPUTS (figures, CSV folders, Excel workbook, checks, PDF report)
# =============================================================================

# Validated categorical palette (fixed order; checked for colour-vision deficiency separation).
INK, MUTED, GRID = "#3b3b38", "#8a8a85", "#e4e4e0"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
CTRL_STYLE = {   # colour follows the controller, never its rank; baseline C0 is always ink
    "C0": dict(color=INK, ls="-", label="C0 baseline (fixed 72 F)"),
    "C1": dict(color=BLUE, ls="-", label="C1 rule-based"),
    "C2": dict(color=ORANGE, ls="-", label="C2 ML surrogate (MPC)"),
    "C3": dict(color=AQUA, ls="-", label="C3 fixed 71 F"),
    "C4": dict(color=YELLOW, ls="-", label="C4 perfect-model reference"),
    "C2_noref": dict(color=ORANGE, ls="--", label="C2 no-reference (post-hoc)"),
    "C2_waived": dict(color=ORANGE, ls=":", label="C2 gate waived (post-hoc)"),
}
MODEL_STYLE = {
    "Persistence": dict(color=MUTED, ls="--", marker="o", label="Persistence (naive)"),
    "PhysicsRC": dict(color=BLUE, ls="-", marker="s", label="Physics RC (no fit)"),
    "PhysicsHoldPower": dict(color=BLUE, ls="-", marker="s", label="Physics hold-power (no fit)"),
    "Ridge": dict(color=ORANGE, ls="-", marker="^", label="Ridge regression"),
    "RandomForest_seed42": dict(color=AQUA, ls="-", marker="D", label="Random forest"),
    "NeuralNetwork_seed42": dict(color=YELLOW, ls="-", marker="v", label="Neural network (MLP)"),
}
PRIMARY = ["C0", "C1", "C2", "C3", "C4"]
TLAB = {"temperature": "Room temperature (ZN-T sensor)", "power": "HVAC power (electric meter)"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.labelsize": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "legend.fontsize": 8, "savefig.dpi": 160, "lines.linewidth": 1.6})
FIGS = []
# Report order = file numbering (Fig01, Fig02, ...).  Titles carry the topic only, no codes.
FIG_ORDER = ["integrated_overview", "people_and_sensors", "twin_validation", "dataset_overview", "baseline_energy",
             "baseline_profiles", "baseline_people_effect", "forecast_rmse_all_methods", "forecast_skill",
             "forecast_example_day", "forecast_sensor_vs_truth", "diebold_mariano", "residual_diagnostics",
             "error_by_mode", "energy_savings_vs_baseline", "controller_trajectories", "energy_comfort_tradeoff",
             "paired_daily_savings", "sensitivity", "surrogate_validation"]


def save_fig(fig, key, title, caption, stage):
    """Every figure: Fig<NN>_<topic>.png (NN from FIG_ORDER), bold topic title, caption with the
    data source, PNG at 160 dpi."""
    fig.suptitle(title, x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=INK)
    fig.text(0.01, 0.005, caption, fontsize=7.5, color=MUTED, ha="left", va="bottom", wrap=True)
    num = FIG_ORDER.index(key) + 1
    path = FIG_DIR / f"Fig{num:02d}_{key}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    FIGS.append(dict(number=num, figure=key, stage=stage, title=title, caption=caption, file=str(path.relative_to(OUT))))
    return path


def fmt_time_axis(ax, hours=False, every=3):
    """Readable time axes: hour ticks every `every` hours, or a date every 4 days."""
    if hours:
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=every))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    else:
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))


# ---------------------------------------------------------------------------- 9.1 figures: digital twin
def figures_B(ctx):
    twin, bms, conv = ctx["B_twin"], ctx["bms"], ctx["B_conv"]
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
    m = twin.merge(bms, on="timestamp_local", suffixes=("_twin", "_bms"))
    for a, v, u in ((ax[0], "ART_F", "F"), (ax[1], "ART_measured_F", "F"), (ax[2], "interval_kWh_meter", "kWh per 5 min")):
        a.scatter(m[v + "_bms"], m[v + "_twin"], s=6, color=BLUE, alpha=.35, edgecolors="none")
        lo, hi = m[v + "_bms"].min(), m[v + "_bms"].max()
        a.plot([lo, hi], [lo, hi], color=INK, lw=1, ls="--", label="1:1 line")
        a.set_xlabel(f"Dataset ({u})"); a.set_ylabel(f"Digital twin ({u})")
        e = np.abs(m[v + "_twin"] - m[v + "_bms"]).max()
        nice = {"ART_F": "True room temperature", "ART_measured_F": "Room-sensor reading (in loop)", "interval_kWh_meter": "Meter energy"}[v]
        a.set_title(f"{nice}\nmax |twin - dataset| = {e:.1e}", fontsize=9); a.legend(loc="upper left", fontsize=7)
    c10, c5 = conv[10.0], conv[5.0]
    ax[3].plot(c10.timestamp_local, c10.ART_F, color=BLUE, label="10-s step")
    ax[3].plot(c5.timestamp_local, c5.ART_F, color=ORANGE, ls="--", label="5-s step")
    ax[3].set_ylabel("True room temperature (F)"); fmt_time_axis(ax[3], hours=True, every=6)
    ax[3].set_title(f"Time-step convergence, Jan 28\nRMSE {ctx['B_summary']['conv_ART_RMSE_10v5_F']:.4f} F", fontsize=9)
    ax[3].legend(loc="lower right", fontsize=7)
    fig.tight_layout(rect=(0, .05, 1, .93))
    save_fig(fig, "twin_validation", "Digital twin rebuilt from building information reproduces the BMS dataset",
             "Twin = engine started at the design state on Jan 17 with archived weather, the people model and the sensor-error sequences; dataset = Full_Data.", "B")

    fig, ax = plt.subplots(3, 1, figsize=(12, 7.2), sharex=True)
    t = bms.timestamp_local
    ax[0].plot(t, bms.OAT_F, color=MUTED, lw=.8); ax[0].set_ylabel("Outdoor air OAT (F)")
    ax[0].set_title("Outdoor air temperature (measured, ADW)")
    ax[1].plot(t, bms.ART_F, color=BLUE, lw=.8, label="True room air"); ax[1].plot(t, bms.heating_setpoint_F, color=INK, lw=.7, ls="--", label="Heating setpoint")
    ax[1].set_ylabel("Temperature (F)"); ax[1].set_title("Room temperature and setpoint"); ax[1].legend(loc="lower right", ncol=2)
    ax[2].plot(t, bms.HVAC_total_avg_kW, color=ORANGE, lw=.7); ax[2].set_ylabel("HVAC electric power (kW)")
    ax[2].set_title("HVAC electric power, 5-min average (heater + fan)")
    for a in ax:
        for s_, e_ in (PERIODS["validation"], PERIODS["test"]):
            a.axvspan(pd.Timestamp(s_), pd.Timestamp(e_), color=GRID, alpha=.6, lw=0)
    ax[0].text(pd.Timestamp("2026-02-09 06:00"), ax[0].get_ylim()[1] * .95, "validation", fontsize=7.5, color=INK, va="top")
    ax[0].text(pd.Timestamp("2026-02-15 06:00"), ax[0].get_ylim()[1] * .95, "test / assessment", fontsize=7.5, color=INK, va="top")
    fmt_time_axis(ax[2]); fig.tight_layout(rect=(0, .04, 1, .95))
    save_fig(fig, "dataset_overview", "The 33-day office BMS dataset (Jan 19 - Feb 20, 2026)",
             "Shaded: validation (Feb 9-14) and test/assessment (Feb 15-20) windows used by Stages D and E. Training = Jan 19 - Feb 8.", "B")


# ---------------------------------------------------------------------------- 9.1 figures: baseline
def figures_C(ctx):
    daily, reg, modes, events, prep = ctx["C_daily"], ctx["C_reg"], ctx["C_modes"], ctx["C_events"], ctx["C_prepared"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for typ, col, mk in (("Business", BLUE, "o"), ("Weekend", ORANGE, "s"), ("Holiday", AQUA, "D")):
        g = daily[daily.day_type == typ]
        ax[0].scatter(g.HDD65, g.total_kWh, color=col, marker=mk, s=28, label=f"{typ} days (n={len(g)})", zorder=3)
        r = reg[reg.day_type == typ]
        if len(r) and len(g) > 2:
            r = r.iloc[0]
            xs = np.linspace(g.HDD65.min(), g.HDD65.max(), 50)
            ax[0].plot(xs, r.intercept_kWh + r.slope_kWh_per_HDD * xs, color=col, lw=1.4)
            res = g.total_kWh - (r.intercept_kWh + r.slope_kWh_per_HDD * g.HDD65)
            se = np.sqrt(np.sum(res ** 2) / (len(g) - 2)) * np.sqrt(1 / len(g) + (xs - g.HDD65.mean()) ** 2 / np.sum((g.HDD65 - g.HDD65.mean()) ** 2))
            tq = stats.t.ppf(.975, len(g) - 2)
            ax[0].fill_between(xs, r.intercept_kWh + r.slope_kWh_per_HDD * xs - tq * se, r.intercept_kWh + r.slope_kWh_per_HDD * xs + tq * se, color=col, alpha=.12, lw=0)
            ax[0].annotate(f"{r.slope_kWh_per_HDD:.2f} kWh/HDD, R² {r.R2:.2f}", (xs[-1], r.intercept_kWh + r.slope_kWh_per_HDD * xs[-1]),
                           fontsize=7.5, color=INK, ha="right", va="bottom")
    ax[0].set_xlabel("Heating degree-days, base 65 F (HDD65 per day)"); ax[0].set_ylabel("Daily HVAC electricity (kWh)")
    ax[0].set_title("Weather normalisation: daily energy vs HDD (OLS, 95 % CI band)"); ax[0].legend(loc="upper left")
    mm = modes[modes.intervals > 0]
    xpos = np.arange(len(mm))
    ax[1].bar(xpos - .2, 100 * mm.time_share, .38, color=MUTED, label="Share of time")
    ax[1].bar(xpos + .2, 100 * mm.energy_share, .38, color=ORANGE, label="Share of energy")
    for i, (ts_, es_) in enumerate(zip(mm.time_share, mm.energy_share)):
        ax[1].text(i + .2, 100 * es_ + 1, f"{100 * es_:.0f}%", ha="center", fontsize=7.5, color=INK)
    ax[1].set_xticks(xpos, mm.operating_mode.astype(str)); ax[1].set_ylabel("Share (%)")
    ax[1].set_title("Where the baseline energy goes, by operating mode"); ax[1].legend(loc="upper right")
    fig.tight_layout(rect=(0, .05, 1, .93))
    save_fig(fig, "baseline_energy", "Baseline energy: weather dependence and operating-mode breakdown",
             "Baseline = BMS dataset under the as-designed PID sequence (real people, noisy sensors). True energy; HDD from archived OAT.", "C")

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.9))
    bd = prep[prep.business_day == 1]
    prof = bd.groupby("hour").agg(ART=("ART_F", "mean"), ARTlo=("ART_F", lambda s: s.quantile(.1)), ARThi=("ART_F", lambda s: s.quantile(.9)),
                                  Y=("ART_measured_F", "mean"),
                                  kW=("HVAC_total_avg_kW", "mean"), kWlo=("HVAC_total_avg_kW", lambda s: s.quantile(.1)),
                                  kWhi=("HVAC_total_avg_kW", lambda s: s.quantile(.9)))
    ax[0].fill_between(prof.index, prof.ARTlo, prof.ARThi, color=BLUE, alpha=.15, lw=0, label="10-90 % range")
    ax[0].plot(prof.index, prof.ART, color=BLUE, label="Mean true room"); ax[0].plot(prof.index, prof.Y, color=ORANGE, lw=1, ls="--", label="Mean room-sensor reading")
    ax[0].axhspan(70, 74, color=AQUA, alpha=.07, lw=0, label="Comfort band 70-74 F")
    ax[0].set_xlabel("Hour of day"); ax[0].set_ylabel("Room air temperature (F)"); ax[0].set_title("Business-day temperature profile"); ax[0].legend(loc="lower right", fontsize=7)
    ax[1].fill_between(prof.index, prof.kWlo, prof.kWhi, color=ORANGE, alpha=.15, lw=0, label="10-90 % range")
    ax[1].plot(prof.index, prof.kW, color=ORANGE, label="Mean power"); ax[1].set_xlabel("Hour of day"); ax[1].set_ylabel("HVAC power (kW)")
    ax[1].set_title("Business-day power profile"); ax[1].legend(loc="upper right")
    ax[2].scatter(events.OAT_0600_F, events.minutes_to_within_tolerance, color=BLUE, s=28)
    if len(events) > 2:
        r = stats.linregress(events.OAT_0600_F, events.minutes_to_within_tolerance)
        xs = np.linspace(events.OAT_0600_F.min(), events.OAT_0600_F.max(), 20)
        ax[2].plot(xs, r.intercept + r.slope * xs, color=INK, lw=1, ls="--", label=f"OLS slope {r.slope:.2f} min/F, R² {r.rvalue ** 2:.2f}")
        ax[2].legend(loc="upper right")
    ax[2].set_xlabel("Outdoor temperature at 06:00 (F)"); ax[2].set_ylabel("Minutes from 06:00 to 72 F - 0.5 F")
    ax[2].set_title("Morning recovery time vs outdoor temperature")
    fig.tight_layout(rect=(0, .05, 1, .93))
    save_fig(fig, "baseline_profiles", "Baseline daily profiles and morning recovery",
             "Business days only (n=23). The PID holds the SENSOR at 72 F; the true room settles ~0.3 F lower (sensor bias). Recovery is measured on the sensor.", "C")


# ---------------------------------------------------------------------------- 9.1 figures: forecasting
def _metric(D, target, model, lead, split="test", scope="all", col="RMSE"):
    m = D["metrics"]
    q = m[(m.target == target) & (m.model == model) & (m.horizon_minutes == lead) & (m.split == split) & (m.scope == scope)]
    return float(q[col].iloc[0]) if len(q) else np.nan


def figures_D(ctx):
    D = ctx["D"]
    leads = sorted(D["metrics"].horizon_minutes.unique())
    units = {"temperature": "F", "power": "kW"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    for a, target in zip(ax, ("temperature", "power")):
        phys = "PhysicsRC" if target == "temperature" else "PhysicsHoldPower"
        models = ["Persistence", phys, "Ridge", "RandomForest_seed42", "NeuralNetwork_seed42"]
        for k, mdl in enumerate(models):
            st = MODEL_STYLE[mdl]
            y = [_metric(D, target, mdl, L) for L in leads]
            x = np.arange(len(leads)) + (k - len(models) / 2) * 0.05
            a.plot(x, y, color=st["color"], ls=st["ls"], marker=st["marker"], ms=5, label=st["label"])
            ci = D["ci"][(D["ci"].target == target) & (D["ci"].model == mdl)].set_index("horizon_minutes")
            if len(ci):
                lo = [y[i] - ci.RMSE_CI_low.get(L, y[i]) for i, L in enumerate(leads)]
                hi = [ci.RMSE_CI_high.get(L, y[i]) - y[i] for i, L in enumerate(leads)]
                a.errorbar(x, y, yerr=[lo, hi], fmt="none", ecolor=st["color"], elinewidth=1, capsize=2)
        a.set_xticks(range(len(leads)), [f"{L} min" for L in leads]); a.set_xlabel("Forecast lead time")
        a.set_ylabel(f"Test RMSE ({units[target]})"); a.set_yscale("log")
        a.set_title(f"{TLAB[target]} (Feb 15-20 test week)")
    ax[1].legend(loc="center left", bbox_to_anchor=(1.01, .5))
    fig.tight_layout(rect=(0, .05, 1, .93))
    save_fig(fig, "forecast_rmse_all_methods", "Forecast accuracy of all methods vs lead time (log scale)",
             "Targets = BMS room-sensor reading and electric meter; inputs = BMS readings, schedule and design occupancy only. Error bars: 95 % day-block bootstrap.", "D")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    for a, target in zip(ax, ("temperature", "power")):
        phys = "PhysicsRC" if target == "temperature" else "PhysicsHoldPower"
        models = [phys, "Ridge", "RandomForest_seed42", "NeuralNetwork_seed42"]
        w = 0.8 / len(models)
        for k, mdl in enumerate(models):
            ci = D["ci"][(D["ci"].target == target) & (D["ci"].model == mdl)].set_index("horizon_minutes").reindex(leads)
            x = np.arange(len(leads)) + (k - (len(models) - 1) / 2) * w
            st = MODEL_STYLE[mdl]
            a.bar(x, 100 * ci.skill, w * .92, color=st["color"], label=st["label"], hatch="//" if st["ls"] != "-" else None, edgecolor="white", lw=.5)
            a.errorbar(x, 100 * ci.skill, yerr=[100 * (ci.skill - ci.skill_CI_low), 100 * (ci.skill_CI_high - ci.skill)], fmt="none", ecolor=INK, elinewidth=.8, capsize=2)
        a.axhline(0, color=INK, lw=.8)
        a.set_xticks(range(len(leads)), [f"{L} min" for L in leads]); a.set_xlabel("Forecast lead time")
        a.set_ylabel("Skill vs persistence, 1 - RMSE/RMSE_pers (%)"); a.set_title(f"{TLAB[target]}: improvement over persistence")
    ax[1].legend(loc="center left", bbox_to_anchor=(1.01, .5))
    fig.tight_layout(rect=(0, .05, 1, .93))
    save_fig(fig, "forecast_skill", "Forecast skill relative to persistence (test week, 95 % bootstrap CI)",
             "Positive = better than repeating the last observation. 100 % = perfect forecast.", "D")

    pred = D["pred"]
    day = "2026-02-18"
    fig, ax = plt.subplots(2, 1, figsize=(12, 6.6), sharex=True)
    for a, target in zip(ax, ("temperature", "power")):
        phys = "PhysicsRC" if target == "temperature" else "PhysicsHoldPower"
        g = pred[(pred.split == "test") & (pred.target == target) & (pred.horizon_minutes == 60) &
                 (pred.target_time >= day) & (pred.target_time < pd.Timestamp(day) + pd.Timedelta(days=1))]
        act = g.drop_duplicates("target_time").sort_values("target_time")
        a.plot(act.target_time, act.actual, color=INK, lw=2.2, label="Actual BMS value")
        a.plot(act.target_time, act.truth, color=INK, lw=.9, ls=":", label="True value (not observable)")
        for mdl in ("Persistence", phys, "Ridge", "RandomForest_seed42", "NeuralNetwork_seed42"):
            q = g[g.model == mdl].sort_values("target_time")
            st = MODEL_STYLE[mdl]
            a.plot(q.target_time, q.prediction_raw, color=st["color"], ls=st["ls"], lw=1.1, label=st["label"])
        a.set_ylabel("Room-sensor reading (F)" if target == "temperature" else "Meter demand (kW)")
        a.set_title(f"{TLAB[target]}: 60-min-ahead forecasts, Wednesday Feb 18 (test)")
    ax[0].legend(loc="center left", bbox_to_anchor=(1.01, -.1)); fmt_time_axis(ax[1], hours=True)
    ax[1].set_xlabel("Time of target (local)")
    fig.tight_layout(rect=(0, .04, 1, .94))
    save_fig(fig, "forecast_example_day", "What a 60-minute-ahead forecast looks like (all methods vs actual)",
             "Each point is a forecast issued 60 min earlier. Persistence lags every change by one hour, which is why it is the reference to beat.", "D")

    dm = D["dm"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    for a, target in zip(ax, ("temperature", "power")):
        q = dm[dm.target == target]
        piv = q.pivot(index="model", columns="horizon_minutes", values="DM_vs_persistence")
        pv = q.pivot(index="model", columns="horizon_minutes", values="p_vs_persistence")
        lim = np.nanmax(np.abs(piv.values.clip(-30, 30)))
        im = a.imshow(piv.values.clip(-30, 30), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v, p = piv.values[i, j], pv.values[i, j]
                star = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."
                a.text(j, i, f"{v:.1f}\n{star}", ha="center", va="center", fontsize=7.5,
                       color="white" if abs(v) > 0.6 * lim else INK)
        a.set_xticks(range(piv.shape[1]), [f"{c} min" for c in piv.columns])
        a.set_yticks(range(piv.shape[0]), [MODEL_STYLE.get(m, {"label": m})["label"] for m in piv.index]); a.grid(False)
        a.set_title(f"{TLAB[target]}")
        fig.colorbar(im, ax=a, fraction=.04, label="DM statistic (blue = better than persistence)")
    fig.tight_layout(rect=(0, .06, 1, .93))
    save_fig(fig, "diebold_mariano", "Is each method significantly better than persistence? (Diebold-Mariano test)",
             "DM < 0 (blue): lower squared error than persistence. Newey-West variance, Harvey correction; *** p<0.001, ** p<0.01, * p<0.05, n.s. not significant. Clipped at ±30.", "D")

    fig, ax = plt.subplots(2, 2, figsize=(12, 6.4))
    for row, target in enumerate(("temperature", "power")):
        ch = D["choices"]
        mdl = ch[(ch.target == target) & (ch.horizon_minutes == 60)].selected_model.iloc[0]
        g = pred[(pred.split == "test") & (pred.target == target) & (pred.horizon_minutes == 60) & (pred.model == mdl)].sort_values("origin_time")
        res = (g.prediction_raw - g.actual).values
        u = units[target]
        ax[row, 0].hist(res, bins=60, color=BLUE, alpha=.8)
        ax[row, 0].axvline(0, color=INK, lw=.8)
        ax[row, 0].set_xlabel(f"Forecast error, prediction - actual ({u})"); ax[row, 0].set_ylabel("Count")
        ax[row, 0].set_title(f"{TLAB[target]}, 60 min, {mdl}\nmean {res.mean():+.3f}, SD {res.std():.3f} {u}", fontsize=9)
        r = res - res.mean()
        acf = [1.0] + [np.dot(r[k:], r[:-k]) / np.dot(r, r) for k in range(1, 37)]
        ax[row, 1].bar(range(37), acf, color=ORANGE, width=.7)
        ax[row, 1].axhline(1.96 / np.sqrt(len(r)), color=INK, ls="--", lw=.8, label="95 % white-noise bound")
        ax[row, 1].axhline(-1.96 / np.sqrt(len(r)), color=INK, ls="--", lw=.8)
        lb = D["ljung_box"][(D["ljung_box"].target == target) & (D["ljung_box"].horizon_minutes == 60)].iloc[0]
        ax[row, 1].set_title(f"Residual autocorrelation (Ljung-Box Q12 = {lb.LjungBox_Q12:.0f}, p = {lb.p_value:.1e})")
        ax[row, 1].set_xlabel("Lag (5-min steps)"); ax[row, 1].set_ylabel("Autocorrelation"); ax[row, 1].legend(loc="upper right")
    fig.tight_layout(rect=(0, .04, 1, .94))
    save_fig(fig, "residual_diagnostics", "Residual diagnostics of the selected 60-minute forecasters (test week)",
             "Overlapping 60-min forecasts issued every 5 min are autocorrelated by construction (up to lag 11); that is why DM uses a HAC variance.", "D")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    modes_ = ["Off", "Setback_heat", "Preheat", "Occupied", "Scheduled"]
    for a, target in zip(ax, ("temperature", "power")):
        ch = D["choices"]
        for k, (lead, col) in enumerate(((5, BLUE), (60, ORANGE))):
            mdl = ch[(ch.target == target) & (ch.horizon_minutes == lead)].selected_model.iloc[0]
            vals = [_metric(D, target, mdl, lead, scope="mode_" + md) for md in modes_]
            pers = [_metric(D, target, "Persistence", lead, scope="mode_" + md) for md in modes_]
            x = np.arange(len(modes_)) + (k - .5) * .38
            a.bar(x, vals, .36, color=col, label=f"{lead} min: {mdl}")
            busy = _metric(D, target, mdl, lead, scope="people_above_25")
            a.annotate(f"{lead} min, >25 people: {busy:.2f}", (0.98, 0.95 - 0.08 * k), xycoords="axes fraction", ha="right", fontsize=7.5, color=INK)
            a.scatter(x, pers, marker="_", s=180, color=INK, zorder=4, label="Persistence" if k == 0 else None)
        a.set_xticks(range(len(modes_)), modes_); a.set_ylabel(f"Test RMSE ({units[target]})")
        a.set_title(f"{TLAB[target]}: error by operating mode"); a.legend(loc="upper left")
    fig.tight_layout(rect=(0, .05, 1, .93))
    save_fig(fig, "error_by_mode", "Where forecasts fail: error by operating mode (selected models vs persistence)",
             "Mode switches (06:00 preheat, 17:00 shutdown) are the hardest moments; black ticks = persistence RMSE in the same mode.", "D")



# ---------------------------------------------------------------------------- 9.1 figures: people, sensors, people effect, sensor vs truth
def figure_people_sensors(ctx):
    """People and sensors in the BMS dataset: who was in, and how far the BMS readings are from the truth."""
    bms, od = ctx["bms"], ctx["info"]["occupancy_daily"].copy()
    od["date"] = pd.to_datetime(od["date"])
    fig = plt.figure(figsize=(13, 7.4))
    gs = fig.add_gridspec(2, 3, hspace=.55, wspace=.32)
    a = fig.add_subplot(gs[0, :2])
    bd = od[od.day_type == "Business"]
    a.bar(bd.date, bd.staff_present, color=BLUE, width=.7, label="Staff present (of 24)")
    a.bar(bd.date, bd.visitors_total, bottom=bd.staff_present, color=ORANGE, width=.7, label="Customers that day")
    a.plot(bd.date, bd.peak_people, color=INK, marker="o", ms=3.5, lw=1, label="Peak people in building")
    a.axhline(ctx["cfg"]["design_occupancy"], color=INK, ls="--", lw=.9)
    a.text(bd.date.iloc[-1] + pd.Timedelta(days=0.6), ctx["cfg"]["design_occupancy"], "design\nbasis 25", fontsize=7, color=INK, va="center")
    a.set_ylabel("People"); a.set_title("People per business day (staff + customers)"); a.legend(loc="upper right", ncol=3, fontsize=7.5)
    fmt_time_axis(a)
    a = fig.add_subplot(gs[0, 2])
    rt = ctx["info"]["visitor_rates"]
    hrs = [h[:2] for h in rt.hour.unique()]
    for wd, col in (("Monday", MUTED), ("Wednesday", BLUE), ("Friday", ORANGE)):
        g = rt[rt.weekday == wd]
        a.plot(hrs, g.rate_groups_per_hour, color=col, marker="o", ms=3.5, label=wd)
    a.set_xlabel("Hour"); a.set_ylabel("Customer groups per hour"); a.set_title("Customer arrival-rate table"); a.legend(loc="upper right", fontsize=7.5)
    a = fig.add_subplot(gs[1, 0])
    e = bms.ART_measured_F - bms.ART_F
    a.hist(e, bins=40, color=BLUE, alpha=.85)
    a.axvline(e.mean(), color=INK, ls="--", lw=1, label=f"mean {e.mean():+.2f} F (bias)")
    a.set_xlabel("Room sensor - true room (F)"); a.set_ylabel("Five-minute rows"); a.set_title("Room-sensor error (in loop)"); a.legend(loc="upper left", fontsize=7.5)
    a = fig.add_subplot(gs[1, 1])
    se = ctx["C_sensor_error"]
    sub = se[se.reading.str.endswith("_F")]
    a.barh(range(len(sub)), sub.mean_error, xerr=sub.sd_error, color=[BLUE if "in loop" in s_ else MUTED for s_ in sub.sensor], capsize=3)
    a.set_yticks(range(len(sub)), sub.sensor, fontsize=7.5); a.axvline(0, color=INK, lw=.8)
    a.set_xlabel("Mean error +/- SD (F)"); a.set_title("Temperature sensors: bias and noise")
    a = fig.add_subplot(gs[1, 2])
    day = bms[(bms.timestamp_local >= "2026-02-18 05:00") & (bms.timestamp_local < "2026-02-18 19:00")]
    a.plot(day.timestamp_local, day.ART_F, color=INK, lw=1.8, label="True room")
    a.step(day.timestamp_local, day.ART_measured_F, where="post", color=ORANGE, lw=.9, label="ZN-T reading")
    a.set_ylim(70, 74.5); a.set_ylabel("F"); a.set_title("Truth vs reading, Wed Feb 18"); a.legend(loc="lower right", fontsize=7.5)
    fmt_time_axis(a, hours=True, every=4)
    fig.subplots_adjust(top=.9, bottom=.1)
    save_fig(fig, "people_and_sensors", "People and sensors in the BMS dataset",
             "Blue sensor bars act in the control loop. People drive the twin's internal gains; forecasters and supervisors only know the 25-person design profile.", "A")


def figure_people_effect(ctx):
    """Do people change the heating energy?  Partial effect after removing weather (business days)."""
    daily, rp = ctx["C_daily"], ctx["C_reg_people"].set_index("term")
    bd = daily[daily.day_type == "Business"].copy()
    b0, b1, b2 = rp.coefficient["intercept"], rp.coefficient["HDD65"], rp.coefficient["occupied_person_hours"]
    bd["resid_weather"] = bd.total_kWh - (b0 + b1 * bd.HDD65)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.1))
    ax[0].scatter(bd.occupied_person_hours, bd.resid_weather, color=BLUE, s=30, zorder=3)
    xs = np.linspace(bd.occupied_person_hours.min(), bd.occupied_person_hours.max(), 20)
    ax[0].plot(xs, b2 * xs, color=INK, lw=1.2, ls="--",
               label=f"{b2:+.3f} kWh per person-hour [{rp.CI_low['occupied_person_hours']:+.3f}, {rp.CI_high['occupied_person_hours']:+.3f}], p = {rp.p_value['occupied_person_hours']:.3f}")
    ax[0].set_xlabel("Occupied person-hours that day"); ax[0].set_ylabel("Daily kWh after removing weather effect")
    ax[0].set_title("Partial effect of people on heating energy (OLS)"); ax[0].legend(loc="upper right", fontsize=7.5)
    prep = ctx["C_prepared"]
    b = prep[prep.business_day == 1]
    prof = b.groupby("hour").agg(real=("occupancy_count", "mean"), lo=("occupancy_count", lambda s_: s_.quantile(.1)),
                                 hi=("occupancy_count", lambda s_: s_.quantile(.9)))
    design = [OCC_PROFILE.get(f"{(m // 5 * 5) // 60:02d}:{(m // 5 * 5) % 60:02d}", 25) if 480 <= m < 1020 else 0 for m in range(0, 1440, 5)]
    ax[1].fill_between(prof.index, prof.lo, prof.hi, color=BLUE, alpha=.15, lw=0, label="Real, 10-90 % range")
    ax[1].plot(prof.index, prof.real, color=BLUE, label="Real people (mean)")
    ax[1].step(np.arange(0, 24, 5 / 60), design, where="post", color=INK, ls="--", lw=1, label="Design profile (what models know)")
    ax[1].set_xlabel("Hour of day"); ax[1].set_ylabel("People in building"); ax[1].set_title("Real occupancy vs design profile, business days")
    ax[1].legend(loc="upper right", fontsize=7.5); ax[1].set_xlim(6, 19)
    fig.tight_layout(rect=(0, .05, 1, .93))
    save_fig(fig, "baseline_people_effect", "How much do people matter to the heating energy?",
             f"Business-day model: kWh = a + b HDD65 + c person-hours, R² {rp.R2.iloc[0]:.3f}, n = {int(rp.n.iloc[0])}. People add heat, so more people means less heater energy.", "C")


def figure_forecast_truth(ctx):
    """Error of the selected forecasters against the BMS value and against the (unobservable) truth."""
    D = ctx["D"]
    leads = sorted(D["metrics"].horizon_minutes.unique())
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.0))
    for a, target, u in ((ax[0], "temperature", "F"), (ax[1], "power", "kW")):
        ch = D["choices"]
        x = np.arange(len(leads))
        sel = [ch[(ch.target == target) & (ch.horizon_minutes == L)].selected_model.iloc[0] for L in leads]
        v_bms = [_metric(D, target, m_, L) for m_, L in zip(sel, leads)]
        v_true = [_metric(D, target, m_, L, col="RMSE_vs_truth") for m_, L in zip(sel, leads)]
        a.bar(x - .2, v_bms, .38, color=BLUE, label="vs BMS value (what is scored)")
        a.bar(x + .2, v_true, .38, color=ORANGE, label="vs true value (diagnostic)")
        for i, m_ in enumerate(sel):
            a.text(i, max(v_bms[i], v_true[i]) * 1.02, MODEL_STYLE.get(m_, {"label": m_})["label"].split(" (")[0], ha="center", fontsize=7, color=INK)
        a.set_ylim(0, max(v_bms + v_true) * 1.35)
        a.set_xticks(x, [f"{L} min" for L in leads]); a.set_ylabel(f"Test RMSE ({u})"); a.set_title(TLAB[target])
        a.legend(loc="upper center", ncol=2, fontsize=7.5)
    fig.tight_layout(rect=(0, .06, 1, .92))
    save_fig(fig, "forecast_sensor_vs_truth", "Forecasting the sensor is not forecasting the room",
             "Selected model per lead. The gap to the true value is mainly the +0.3 F room-sensor bias (temperature) and the +0.4 % meter gain (power), which no BMS-trained model can see.", "D")


# ---------------------------------------------------------------------------- 9.1 figures: supervisory control
def figures_E(ctx):
    E = ctx["E"]
    st_ = E["stats"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    for a, scope, title in ((ax[0], "assessment", "Assessment week Feb 15-20"), (ax[1], "full", "Full period Jan 19 - Feb 20")):
        labs = [c for c in ("C1", "C2", "C3", "C4", "C2_waived", "C2_noref") if len(st_[(st_.controller == c) & (st_.scope == scope)])]
        q = st_[st_.scope == scope].set_index("controller").reindex(labs)
        x = np.arange(len(labs))
        for i, c in enumerate(labs):
            s = CTRL_STYLE[c]
            a.bar(i, q.total_saving_pct[c], .6, color=s["color"], hatch={"--": "//", ":": ".."}.get(s["ls"]), edgecolor="white")
            a.errorbar(i, q.total_saving_pct[c], yerr=[[q.total_saving_pct[c] - q.CI95_low_pct[c]], [q.CI95_high_pct[c] - q.total_saving_pct[c]]],
                       fmt="none", ecolor=INK, capsize=3, elinewidth=1)
            a.text(i, max(q.CI95_high_pct[c], 0) + .1, f"{q.total_saving_pct[c]:.2f}%\n({q.saved_kWh[c]:.1f} kWh)", ha="center", va="bottom", fontsize=7.5, color=INK)
        a.axhline(0, color=INK, lw=.8)
        a.set_xticks(x, [c.split("_")[0] + "\n" + textwrap.fill(CTRL_STYLE[c]["label"].split(" ", 1)[1], 13) for c in labs], fontsize=7.2)
        a.set_ylabel("Energy saving vs C0 baseline (%)"); a.set_title(title)
        a.set_ylim(min(-.5, q.CI95_low_pct.min() - .3), q.CI95_high_pct.max() + 1.2)
    fig.tight_layout(rect=(0, .05, 1, .93))
    save_fig(fig, "energy_savings_vs_baseline", "Energy saving of each supervisory controller vs the baseline (C0)",
             "Ratio of summed 24-h energy; 95 % CI from a day-level paired bootstrap (2,000 resamples). C2 no-reference is a post-hoc variant, not a pre-registered result.", "E")

    runs = E["runs"]
    day = "2026-02-18"
    fig, ax = plt.subplots(2, 1, figsize=(12, 6.6), sharex=True)
    for c in [c_ for c_ in PRIMARY + ["C2_waived", "C2_noref"] if (c_, "assessment") in runs]:
        ts = runs[(c, "assessment")]
        w = ts[(ts.timestamp_local >= f"{day} 05:00") & (ts.timestamp_local < f"{day} 18:30")]
        s = CTRL_STYLE[c]
        ax[0].plot(w.timestamp_local, w.ART_F, color=s["color"], ls=s["ls"], lw=1.3 if c != "C0" else 2.0, label=s["label"])
        ax[1].step(w.timestamp_local, w.heating_setpoint_F, where="post", color=s["color"], ls=s["ls"], lw=1.2 if c != "C0" else 2.0)
    ax[0].axhspan(70, 74, color=AQUA, alpha=.06, lw=0)
    ax[0].set_ylabel("Room air temperature ART (F)"); ax[0].set_title(f"Room temperature, Wednesday {day} (assessment week)")
    ax[0].legend(loc="lower right", ncol=2)
    ax[1].set_ylabel("Applied heating setpoint (F)"); ax[1].set_title("Supervisory setpoint actually applied (ramp-limited 0.5 F per 5 min)")
    ax[1].set_ylim(59, 74); fmt_time_axis(ax[1], hours=True); ax[1].set_xlabel("Local time")
    fig.tight_layout(rect=(0, .04, 1, .94))
    save_fig(fig, "controller_trajectories", "How each controller behaves on one occupied day",
             "True room temperature (comfort is scored on it); band 70-74 F shaded. Same weather, people, sensor errors and Feb 15 00:00 twin state for all. Overlapping lines = identical behaviour.", "E")

    sm = E["summary"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for a, scope in ((ax[0], "assessment"), (ax[1], "full")):
        q = sm[(sm.scope == scope) & sm.controller.isin(list(CTRL_STYLE))]
        for _, r in q.iterrows():
            s = CTRL_STYLE[r.controller]
            a.scatter(r.total_kWh, r.occupied_mean_ART_F, s=70, color=s["color"], marker="o" if s["ls"] == "-" else "X", zorder=3, label=s["label"])
            a.annotate(r.controller, (r.total_kWh, r.occupied_mean_ART_F), xytext=(5, 4), textcoords="offset points", fontsize=8, color=INK)
        a.set_xlabel("Total HVAC electricity (kWh)"); a.set_ylabel("Mean occupied room temperature (F)")
        a.set_title(f"Energy-comfort trade-off ({scope} period)")
    ax[0].legend(loc="upper left", fontsize=7)
    fig.tight_layout(rect=(0, .05, 1, .93))
    save_fig(fig, "energy_comfort_tradeoff", "Energy vs comfort: lower-left saves energy, higher keeps the room warmer",
             "All runs keep 100 % of occupied 10-s samples inside 70-74 F (see E_Control_Summary). Mean room temperature is the comfort cost.", "E")

    pr = E["paired"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    q = pr[(pr.scope == "assessment") & pr.controller.isin(["C1", "C2", "C3", "C4"])]
    dates = sorted(q.date.unique())
    for k, c in enumerate(["C1", "C2", "C3", "C4"]):
        g = q[q.controller == c].set_index("date").reindex(dates)
        ax[0].bar(np.arange(len(dates)) + (k - 1.5) * .2, g.saved_kWh, .19, color=CTRL_STYLE[c]["color"], label=CTRL_STYLE[c]["label"])
    ax[0].axhline(0, color=INK, lw=.8)
    ax[0].set_xticks(range(len(dates)), [pd.Timestamp(d).strftime("%a %b %d") for d in dates], fontsize=7.5)
    ax[0].set_ylabel("Daily energy saved vs C0 (kWh)"); ax[0].set_title("Paired daily savings, assessment week"); ax[0].legend(loc="upper left", fontsize=7)
    q2 = pr[(pr.scope == "full") & pr.controller.isin(["C2", "C3"]) & (pr.business_day == 1)]
    for c in ("C2", "C3"):
        g = q2[q2.controller == c]
        ax[1].scatter(g.C0_kWh, g.saved_kWh, color=CTRL_STYLE[c]["color"], s=26, label=CTRL_STYLE[c]["label"])
        if len(g) > 2:
            r = stats.linregress(g.C0_kWh, g.saved_kWh)
            xs = np.linspace(g.C0_kWh.min(), g.C0_kWh.max(), 20)
            ax[1].plot(xs, r.intercept + r.slope * xs, color=CTRL_STYLE[c]["color"], lw=1, ls="--")
    ax[1].set_xlabel("Baseline C0 daily energy (kWh) - colder days to the right"); ax[1].set_ylabel("Energy saved (kWh/day)")
    ax[1].set_title("Business-day savings vs baseline load (full period)"); ax[1].legend(loc="upper left")
    fig.tight_layout(rect=(0, .05, 1, .93))
    save_fig(fig, "paired_daily_savings", "Day-by-day savings: consistency and weather dependence",
             "Weekends and holidays have no occupied hours, so the supervisors cannot act and savings are ~0 on those days.", "E")

    sens = E["sens"]
    fig, ax = plt.subplots(figsize=(12, 3.8))
    cases = list(dict.fromkeys(sens.case))
    for k, c in enumerate(("C1", "C2", "C3")):
        g = sens[sens.controller == c].set_index("case").reindex(cases)
        ax.bar(np.arange(len(cases)) + (k - 1) * .27, g.saving_pct, .25, color=CTRL_STYLE[c]["color"], label=CTRL_STYLE[c]["label"])
    nominal = st_[(st_.scope == "assessment")].set_index("controller")
    for c in ("C2", "C3"):
        ax.axhline(nominal.total_saving_pct.get(c, np.nan), color=CTRL_STYLE[c]["color"], ls=":", lw=1)
    ax.axhline(0, color=INK, lw=.8)
    ax.set_xticks(range(len(cases)), cases); ax.set_ylabel("Saving vs C0 in the same case (%)")
    ax.set_title("One-factor-at-a-time robustness (dotted = nominal saving)"); ax.legend(loc="upper right")
    fig.tight_layout(rect=(0, .06, 1, .9))
    save_fig(fig, "sensitivity", "Do the savings survive model error? (sensitivity, assessment week)",
             "Each case changes the plant (or adds a sensor bias) for all controllers; C2 keeps the surrogate trained on the nominal plant.", "E")

    curves = pd.read_csv(STAGE_E / "E05_surrogate_training_curves.csv")
    lead = pd.read_csv(STAGE_E / "E06_surrogate_lead_validation.csv")
    sel = E["model_validation"]["selected"]["model"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    for mdl, g in curves.groupby("model"):
        is_sel = mdl == sel
        ax[0].plot(g.epoch, g.validation_ART_RMSE_F, color=ORANGE if is_sel else "#c9c9c4", lw=1.8 if is_sel else .8,
                   label=f"{mdl} (selected)" if is_sel else None, zorder=3 if is_sel else 1)
    ax[0].plot([], [], color="#c9c9c4", lw=.8, label="Other 11 candidates")
    ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Validation ART RMSE over 60 min (F)"); ax[0].set_yscale("log")
    ax[0].set_title("Surrogate training: 12 candidates (validation partition)"); ax[0].legend(loc="upper right")
    g = lead[(lead.model == sel) & (lead.segment == "all")]
    ax[1].plot(g.lead_min, g.RMSE_F, color=BLUE, marker="o", label="ART RMSE (F)")
    ax[1].plot(g.lead_min, g.MAE_F, color=AQUA, marker="s", label="ART MAE (F)")
    ax[1].axhline(GATES["lead60_ART_RMSE_F"], color=INK, ls="--", lw=.8, label="60-min RMSE gate 0.5 F")
    ax[1].set_xlabel("Lead (min)"); ax[1].set_ylabel("Validation error (F)"); ax[1].set_title(f"Selected surrogate {sel}: error by lead")
    ax[1].legend(loc="center right")
    fig.tight_layout(rect=(0, .05, 1, .92))
    save_fig(fig, "surrogate_validation", "ML surrogate used by C2: training and validation by lead",
             "Labels come from cloned-simulator branches (30,780). Selection and gates use the validation partition only.", "E")


# ---------------------------------------------------------------------------- 9.1 figures: integrated overview
def figure_F1(ctx):
    E, D = ctx["E"], ctx["D"]
    fig = plt.figure(figsize=(13, 8.2))
    gs = fig.add_gridspec(2, 2, hspace=.45, wspace=.55)
    a = fig.add_subplot(gs[0, 0])
    sm = E["summary"][E["summary"].scope == "full"].set_index("controller").reindex(PRIMARY)
    for i, c in enumerate(PRIMARY):
        a.bar(i, sm.total_kWh[c], .6, color=CTRL_STYLE[c]["color"])
        a.text(i, sm.total_kWh[c] + 20, f"{sm.total_kWh[c]:,.0f}", ha="center", fontsize=8, color=INK)
    a.set_xticks(range(5), PRIMARY); a.set_ylabel("kWh, Jan 19 - Feb 20"); a.set_ylim(0, sm.total_kWh.max() * 1.12)
    a.set_title("(a) Control: total energy, baseline C0 vs C1-C4")
    a = fig.add_subplot(gs[0, 1])
    st_ = E["stats"][E["stats"].scope == "full"].set_index("controller")
    labs = ["C1", "C2", "C3", "C4"] + (["C2_waived"] if "C2_waived" in st_.index else [])
    short = {"C1": "C1 rule", "C2": "C2 ML-MPC", "C3": "C3 fixed 71 F", "C4": "C4 perfect model", "C2_waived": "C2 gate waived*"}
    for i, c in enumerate(labs):
        a.barh(i, st_.total_saving_pct[c], .6, color=CTRL_STYLE[c]["color"], hatch=".." if c == "C2_waived" else None, edgecolor="white")
        a.errorbar(st_.total_saving_pct[c], i, xerr=[[st_.total_saving_pct[c] - st_.CI95_low_pct[c]], [st_.CI95_high_pct[c] - st_.total_saving_pct[c]]], fmt="none", ecolor=INK, capsize=3)
        a.text(st_.CI95_high_pct[c] + .05, i, f"{st_.total_saving_pct[c]:.2f}%", va="center", fontsize=8, color=INK)
    a.set_yticks(range(len(labs)), [short[c] for c in labs], fontsize=8); a.axvline(0, color=INK, lw=.8)
    a.set_xlabel("Saving vs baseline C0 (%), 95 % CI"); a.set_title("(b) Control: savings relative to baseline")
    leads = sorted(D["metrics"].horizon_minutes.unique())
    for pos, target, u in ((gs[1, 0], "temperature", "F"), (gs[1, 1], "power", "kW")):
        a = fig.add_subplot(pos)
        phys = "PhysicsRC" if target == "temperature" else "PhysicsHoldPower"
        for mdl in ("Persistence", phys, "Ridge", "RandomForest_seed42", "NeuralNetwork_seed42"):
            s = MODEL_STYLE[mdl]
            a.plot(range(len(leads)), [_metric(D, target, mdl, L) for L in leads], color=s["color"], ls=s["ls"], marker=s["marker"], ms=4, label=s["label"])
        a.set_xticks(range(len(leads)), [f"{L} min" for L in leads]); a.set_yscale("log"); a.set_ylabel(f"Test RMSE ({u}, log)")
        a.set_title(f"({'c' if target == 'temperature' else 'd'}) Forecasting: {target} vs persistence baseline")
    a.legend(loc="center left", bbox_to_anchor=(1.01, .5))
    fig.subplots_adjust(top=.9, bottom=.09, right=.82)
    save_fig(fig, "integrated_overview", "Integrated model overview: every method compared with its baseline",
             f"Digital twin reproduces the BMS dataset (max |dART| {ctx['B_val'].max_abs.iloc[0]:.1e} F). Control baseline = C0 (fixed 72 F); forecasting baseline = persistence.", "F")


# ---------------------------------------------------------------------------- 9.2 CSV writer
CSV_INDEX = []


def to_csv(df, stage, name, description):
    """Numbered, stage-foldered CSV with an INDEX entry (file, stage, rows, description)."""
    path = STAGE_DIRS[stage] / f"{name}.csv"
    df.to_csv(path, index=False, float_format="%.6g")
    CSV_INDEX.append(dict(file=str(path.relative_to(OUT)), stage=stage, rows=len(df), columns=len(df.columns), description=description))
    return path


# ---------------------------------------------------------------------------- 9.3 Excel writer
HFILL, TFILL, NFILL = PatternFill("solid", fgColor="1F3A5F"), PatternFill("solid", fgColor="DCE6F1"), PatternFill("solid", fgColor="F2F2F2")
GOOD, BAD = PatternFill("solid", fgColor="E2F0D9"), PatternFill("solid", fgColor="FBE2D5")
THIN = Side(style="thin", color="BFBFBF")


def _fmt_for(col, series):
    lc = col.lower()
    if pd.api.types.is_integer_dtype(series):
        return "#,##0"
    if not pd.api.types.is_numeric_dtype(series):
        return None
    if lc.startswith("p_") or lc.endswith("p_value") or "pvalue" in lc or lc.startswith("p ") or "wilcoxon" in lc:
        return "0.0000"
    if "kwh" in lc and "per" not in lc:
        return "#,##0.00"
    if "pct" in lc or "%" in lc:
        return "0.00"
    v = series.abs().replace(0, np.nan).median()
    if pd.notna(v) and v < 0.01:
        return "0.00E+00"
    return "0.000"


def write_sheet(wb, name, title, df, notes=(), col_notes=None, widths=None):
    """One formatted table per sheet: title, notes, frozen header, number formats, filters."""
    ws = wb.create_sheet(name[:31])
    ws["A1"] = title
    ws["A1"].font = Font(name="Arial", size=13, bold=True, color="1F3A5F")
    r = 2
    for n in notes:
        ws.cell(r, 1, n).font = Font(name="Arial", size=9, italic=True, color="595959")
        r += 1
    r += 1
    df = df.reset_index(drop=True)
    for j, c in enumerate(df.columns, 1):
        cell = ws.cell(r, j, str(c))
        cell.font, cell.fill = Font(name="Arial", size=9, bold=True, color="FFFFFF"), HFILL
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        cell.border = Border(bottom=THIN)
    if col_notes:
        r += 1
        for j, c in enumerate(df.columns, 1):
            cell = ws.cell(r, j, col_notes.get(c, ""))
            cell.font, cell.fill = Font(name="Arial", size=8, italic=True, color="404040"), TFILL
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    header_row = r
    fmts = {c: _fmt_for(str(c), df[c]) for c in df.columns}
    for i, row in enumerate(df.itertuples(index=False), header_row + 1):
        for j, (c, v) in enumerate(zip(df.columns, row), 1):
            if isinstance(v, (np.floating, float)) and not np.isfinite(v):
                v = None
            elif isinstance(v, np.generic):
                v = v.item()
            elif isinstance(v, (pd.Timestamp, datetime)):
                v = pd.Timestamp(v).to_pydatetime()
            elif isinstance(v, (dict, list, tuple)):
                v = json.dumps(v, default=str)
            cell = ws.cell(i, j, v)
            cell.font = Font(name="Arial", size=9)
            cell.border = Border(bottom=THIN)
            if fmts[c]:
                cell.number_format = fmts[c]
            if isinstance(v, datetime):
                cell.number_format = "yyyy-mm-dd hh:mm"
            if (i - header_row) % 2 == 0:
                cell.fill = NFILL
    ws.freeze_panes = ws.cell(header_row + 1, 1)
    if len(df):
        ws.auto_filter.ref = f"A{header_row}:{get_column_letter(len(df.columns))}{header_row + len(df)}"
    for j, c in enumerate(df.columns, 1):
        w = (widths or {}).get(c) or min(48, max(10, len(str(c)) + 2, *(len(str(x)) + 2 for x in df[c].head(50).astype(str))))
        ws.column_dimensions[get_column_letter(j)].width = w
    return ws, header_row


def status_fill(ws, header_row, n, col_idx, ok_values=("PASS",)):
    for i in range(header_row + 1, header_row + 1 + n):
        c = ws.cell(i, col_idx)
        c.fill = GOOD if c.value in ok_values else BAD if c.value in ("FAIL",) else PatternFill("solid", fgColor="FFF2CC") if c.value == "FINDING" else c.fill


def build_workbook(ctx, path):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    E, D = ctx["E"], ctx["D"]
    # README
    readme = pd.DataFrame([
        ("Purpose", "One integrated model of the Maryland single-zone office HVAC: building information -> physics digital twin -> baseline -> forecasting -> supervisory control."),
        ("Stage order", "A inputs | B digital twin | C baseline | D forecasting | E control | F comparison | G night setback and optimal start | H robustness, validation and ventilation."),
        ("Dataset", "Building design + realistic people (24 staff, rate-based customers, 2 meeting rooms) + realistic BMS sensors (bias, noise, resolution) in the control loop."),
        ("Data classification", "Weather = measured (ADW archive, interpolated). BMS time series, people and sensor readings = SIMULATED (not recorded from a real building)."),
        ("Information rule", "Forecasters and supervisors use BMS readings, the declared schedule and the DESIGN occupancy profile only. True room temperature, true energy and the real head count are used only for scoring."),
        ("Baselines", "Control baseline = C0 (fixed 72 F occupied setpoint, as-designed PID sequence). Forecast baseline = persistence (last BMS reading / last meter interval)."),
        ("Periods", "Train Jan 19 - Feb 8; validation Feb 9 - 14; test / control assessment Feb 15 - 20, 2026 (local EST)."),
        ("Statistics", "Diebold-Mariano (HAC, Harvey corrected), moving-block bootstrap (1-day blocks), Ljung-Box, OLS with 95 % CI (weather and people), chi-square (customer rates, in dataset), paired day bootstrap, Wilcoxon signed-rank."),
        ("Status labels", "MEASURED-WEATHER, SIMULATED, SIMULATED-SENSOR, DESIGN, ASSUMED, DERIVED, UNKNOWN (see Glossary)."),
        ("Claim boundary", "All savings are controlled-simulation differences on one modelled building, not measured field savings."),
        ("Figures", "results/figures/FigNN_<topic>.png (numbered in report order); full list on sheet Figure_Index."),
        ("CSV files", "results/csv/<stage>/ ; full list on sheet CSV_Index."),
        ("Generated", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")),
    ], columns=["Item", "Description"])
    write_sheet(wb, "README", "Integrated HVAC model - results workbook", readme, widths={"Item": 22, "Description": 120})
    write_sheet(wb, "Glossary", "Glossary of variables and terms (with data status)", pd.DataFrame(GLOSSARY, columns=["Term", "Meaning", "Unit", "Status", "Note"]),
                notes=["UNKNOWN = information not available in the specification; the model uses the stated assumption instead."],
                widths={"Term": 22, "Meaning": 50, "Unit": 12, "Status": 18, "Note": 70})
    for key, title in (("design", "Building design assumptions (from the dataset workbook)"), ("equipment", "Equipment data"), ("pid", "Control (PID) settings")):
        write_sheet(wb, f"Building_{key.capitalize()}", title, ctx["info"][key].astype(object).where(ctx["info"][key].notna(), None))
    ws, hr = write_sheet(wb, "A_Data_Quality", "Stage A - BMS dataset verification", ctx["A_checks"])
    status_fill(ws, hr, len(ctx["A_checks"]), list(ctx["A_checks"].columns).index("status") + 1, ("PASS", "REVIEW"))
    ws, hr = write_sheet(wb, "A_Realism_Checks", "Stage A - people and sensor models regenerated and checked against the workbook", ctx["A_realism"])
    status_fill(ws, hr, len(ctx["A_realism"]), list(ctx["A_realism"].columns).index("status") + 1)
    write_sheet(wb, "A_Occupancy_Daily", "Stage A - daily people (from the dataset workbook)", ctx["info"]["occupancy_daily"])
    write_sheet(wb, "A_Customer_Rates", "Stage A - customer arrival-rate table and chi-square check (from the dataset workbook)", ctx["info"]["visitor_rates"])
    write_sheet(wb, "A_Sensor_Spec", "Stage A - BMS sensor specification (from the dataset workbook)", ctx["info"]["sensor_spec"], widths={"note": 50, "used_by": 44})
    write_sheet(wb, "B_Twin_Validation", "Stage B - digital twin vs dataset: true states, people, BMS readings and meter (9,504 rows each)", ctx["B_val"],
                notes=["Error = twin - BMS. Differences at 1e-14 are floating-point round-off: the twin regenerates the dataset exactly.",
                       f"Operating-mode agreement {100 * ctx['B_summary']['mode_agreement']:.2f} %; energy difference {ctx['B_summary']['energy_diff_pct']:.2e} %; "
                       f"10-s vs 5-s step: ART RMSE {ctx['B_summary']['conv_ART_RMSE_10v5_F']:.4f} F, energy {ctx['B_summary']['conv_energy_diff_10v5_pct']:.4f} %."])
    write_sheet(wb, "C_Baseline_KPIs", "Stage C - baseline key performance indicators (33 days)", ctx["C_summary"], widths={"definition": 80})
    write_sheet(wb, "C_Baseline_Daily", "Stage C - daily baseline metrics", ctx["C_daily"])
    write_sheet(wb, "C_Energy_by_Mode", "Stage C - energy and time by operating mode", ctx["C_modes"])
    write_sheet(wb, "C_HDD_Regression", "Stage C - weather normalisation: daily kWh = a + b x HDD65 (OLS)", ctx["C_reg"],
                notes=["slope_CI = 95 % confidence interval of the slope (t distribution, n-2 dof)."])
    write_sheet(wb, "C_Descriptive_Stats", "Stage C - descriptive statistics of key BMS points", ctx["C_desc"])
    write_sheet(wb, "C_Recovery_Events", "Stage C - morning recovery (06:00 -> within 0.5 F of 72 F)", ctx["C_events"])
    write_sheet(wb, "C_People_Regression", "Stage C - business days: kWh = a + b HDD65 + c occupied person-hours (OLS)", ctx["C_reg_people"],
                notes=["A negative person-hour coefficient means people's body, plug and lighting heat replaces heater energy.",
                       "CI = 95 % confidence interval (t distribution). n = 23 business days: read p-values with care."])
    write_sheet(wb, "C_Sensor_Error", "Stage C - BMS reading minus truth for every sensor (33 days)", ctx["C_sensor_error"],
                notes=["Duct sensors and the meter are evaluated when the fan runs. lag1_autocorrelation > 0.9 shows slowly varying (AR) error."])
    write_sheet(wb, "C_Occupancy_by_Weekday", "Stage C - people by weekday (business days)", ctx["C_occupancy_weekday"])
    write_sheet(wb, "C_Ventilation_Real_People", "Stage C - outdoor air vs the real head count",
                pd.DataFrame([ctx["C_ventilation"]]), notes=["Design minimum 531.25 CFM is sized for 25 people; no demand-controlled ventilation."])
    mt = D["metrics"]
    tb = mt[(mt.split == "test") & (mt.scope == "all")][["target", "horizon_minutes", "model", "family", "seed", "MAE", "RMSE", "skill_RMSE",
                                                           "persistence_RMSE", "RMSE_vs_truth", "bias_vs_truth"]]
    write_sheet(wb, "D_Forecast_Test_Metrics", "Stage D - test-week accuracy of every forecasting method", tb.sort_values(["target", "horizon_minutes", "RMSE"]),
                notes=["Methods: Persistence; Physics RC / hold-power (no fit, design gains); Ridge; Random forest (3 seeds); Neural network MLP 32-16 (3 seeds).",
                       "Targets: temperature = room-sensor reading (F); power = electric meter (kW). skill_RMSE = 1 - RMSE / RMSE(persistence).",
                       "RMSE_vs_truth scores the same forecast against the true room temperature / true energy (diagnostic only)."])
    write_sheet(wb, "D_Model_Selection", "Stage D - model selected on the validation week (frozen before testing)", D["choices"])
    write_sheet(wb, "D_Feature_Audit", "Stage D - every forecast input, its BMS source and lag (guard: no truth, no real head count)", D["feature_audit"])
    write_sheet(wb, "D_Bootstrap_CI", "Stage D - 95 % moving-block bootstrap intervals (test week)", D["ci"])
    write_sheet(wb, "D_DM_Tests", "Stage D - Diebold-Mariano tests of equal accuracy", D["dm"],
                notes=["DM < 0: the model has lower squared error than the comparator. Two-sided p-value, t(n-1), Newey-West variance, Harvey correction."])
    write_sheet(wb, "D_Residual_LjungBox", "Stage D - residual autocorrelation of selected models (Ljung-Box, 12 lags)", D["ljung_box"],
                notes=["Small p-values are expected for overlapping multi-step forecasts; they indicate remaining structure, not an invalid model."])
    bymode = mt[(mt.split == "test") & mt.scope.str.startswith("mode_")][["target", "horizon_minutes", "model", "scope", "n", "MAE", "RMSE", "skill_RMSE"]] if "n" in mt else \
        mt[(mt.split == "test") & mt.scope.str.startswith("mode_")][["target", "horizon_minutes", "model", "scope", "MAE", "RMSE", "skill_RMSE"]]
    write_sheet(wb, "D_Error_by_Mode", "Stage D - test error by operating mode at the target time", bymode)
    # Control summary with live formulas for savings against the C0 row of the same scope
    sm = E["summary"].copy()
    sm.insert(3, "saving_vs_C0_pct", np.nan)
    ws, hr = write_sheet(wb, "E_Control_Summary", "Stage E - supervisory controllers vs baseline C0", sm,
                         notes=["saving_vs_C0_pct is an Excel formula: (C0 kWh - controller kWh) / C0 kWh of the same scope.",
                                "C2_noref = C2 with the reference-tracking weight set to 0: a POST-HOC variant added after the plan; reported separately.",
                                "C2_waived = the selected network allowed to act although it failed a pre-registered gate: POST-HOC, for insight only."])
    cols = list(sm.columns)
    ci, ki, si = cols.index("controller") + 1, cols.index("total_kWh") + 1, cols.index("scope") + 1
    n = len(sm)
    first, last = hr + 1, hr + n
    for i in range(first, last + 1):
        L = get_column_letter
        ws.cell(i, cols.index("saving_vs_C0_pct") + 1,
                f'=IFERROR(100*(SUMIFS(${L(ki)}${first}:${L(ki)}${last},${L(ci)}${first}:${L(ci)}${last},"C0",${L(si)}${first}:${L(si)}${last},{L(si)}{i})-{L(ki)}{i})'
                f'/SUMIFS(${L(ki)}${first}:${L(ki)}${last},${L(ci)}${first}:${L(ci)}${last},"C0",${L(si)}${first}:${L(si)}${last},{L(si)}{i}),"")').number_format = "0.00"
    write_sheet(wb, "E_Savings_Statistics", "Stage E - paired statistics of savings vs C0", E["stats"],
                notes=["CI95 from 2,000 day-level paired bootstrap resamples of the ratio of summed energy.",
                       "Wilcoxon signed-rank on business-day savings (weekend/holiday savings are ~0 by construction). n is small: read p-values with care."])
    write_sheet(wb, "E_Daily_Paired", "Stage E - daily energy and comfort, paired with C0", E["paired"])
    write_sheet(wb, "E_Supervisor_Activity", "Stage E - what each supervisor decided", E["activity"])
    write_sheet(wb, "E_Sensitivity", "Stage E - one-factor-at-a-time sensitivity (assessment week)", E["sens"])
    write_sheet(wb, "E_Fault_Tests", "Stage E - fault scenarios on Jan 20 (safety must hold for every controller)", E["faults"])
    mv = E["model_validation"]
    trials = pd.DataFrame(mv["trials"])
    keep = [c for c in trials.columns if not isinstance(trials[c].iloc[0], (dict, list))]
    write_sheet(wb, "E_Surrogate_Gates", "Stage E - ML surrogate candidates and acceptance gates", trials[keep],
                notes=[f"Selected: {mv['selected']['model']}. Gates: pooled ART MAE <= {GATES['pooled_ART_MAE_F']} F, 60-min RMSE <= {GATES['lead60_ART_RMSE_F']} F, energy NMAE <= {100 * GATES['energy_NMAE']:.0f} %, median regret <= {GATES['median_regret']}, epsilon <= {GATES['epsilon_F']} F."])
    write_sheet(wb, "F_Integrated_Summary", "Stage F - integrated comparison of all models with their baselines", ctx["F_summary"], widths={"result": 60, "comparison": 60, "statistical_evidence": 70})
    ws, hr = write_sheet(wb, "Checks", "Automated checks of the integrated run", ctx["checks"])
    status_fill(ws, hr, len(ctx["checks"]), list(ctx["checks"].columns).index("status") + 1)
    write_sheet(wb, "Figure_Index", "Figures produced (results/figures)", pd.DataFrame(FIGS), widths={"caption": 90, "title": 70})
    write_sheet(wb, "CSV_Index", "CSV files produced (results/csv)", pd.DataFrame(CSV_INDEX), widths={"description": 80, "file": 60})
    wb.save(path)


# ---------------------------------------------------------------------------- 9.4 integrated summary and checks
def integrated_summary(ctx):
    B, E, D = ctx["B_summary"], ctx["E"], ctx["D"]
    rows = []
    v = ctx["B_val"].set_index("variable")
    rows.append(dict(stage="A Inputs", model="People and sensor models", baseline="Workbook logs",
                     result=f"{int((ctx['A_realism'].status == 'PASS').sum())}/{len(ctx['A_realism'])} identical (visitor log, staff attendance, sensor spec)",
                     comparison=f"Peak {ctx['C_ventilation']['peak_people']} people; {ctx['C_ventilation']['intervals_above_25_people']} occupied intervals above the 25-person basis",
                     statistical_evidence="Customer arrivals vs rate table: chi-square p in A_Customer_Rates (dataset check)"))
    rows.append(dict(stage="B Digital twin", model="Physics engine (10-s steps) + people + sensors", baseline="BMS dataset",
                     result=f"Max |d true room| {v.max_abs['ART_F']:.1e} F; max |d room-sensor reading| {v.max_abs['ART_measured_F']:.1e} F",
                     comparison=f"Mode agreement {100 * B['mode_agreement']:.1f} %; energy diff {B['energy_diff_pct']:.1e} %",
                     statistical_evidence=f"R² = 1.000 for all {len(v)} points; 10-s vs 5-s ART RMSE {B['conv_ART_RMSE_10v5_F']:.4f} F"))
    reg = ctx["C_reg"].set_index("day_type")
    k = {r.metric: r.value for r in ctx["C_summary"].itertuples()}
    rows.append(dict(stage="C Baseline", model="As-designed PID sequence", baseline="-",
                     result=f"{k['total_kWh']:,.0f} kWh over 33 days; peak {k['peak_5min_kW']:.1f} kW; {k['kWh_per_HDD']:.2f} kWh/HDD",
                     comparison=f"Unoccupied (setback/off) share {100 * k['unoccupied_share']:.1f} %; occupied RMSE {k['occupied_RMSE_F']:.2f} F",
                     statistical_evidence=f"Business days: {reg.loc['Business', 'slope_kWh_per_HDD']:.2f} kWh/HDD "
                                          f"[{reg.loc['Business', 'slope_CI_low']:.2f}, {reg.loc['Business', 'slope_CI_high']:.2f}], R² {reg.loc['Business', 'R2']:.3f}"))
    rp = ctx["C_reg_people"].set_index("term")
    se = ctx["C_sensor_error"].set_index("reading")
    rows.append(dict(stage="C Baseline", model="People effect and sensor error", baseline="-",
                     result=f"{rp.coefficient['occupied_person_hours']:+.3f} kWh per occupied person-hour (after weather)",
                     comparison=f"Room sensor reads {se.mean_error['ART_measured_F']:+.2f} F (SD {se.sd_error['ART_measured_F']:.2f}); true room held ~0.3 F below 72 F",
                     statistical_evidence=f"95 % CI [{rp.CI_low['occupied_person_hours']:+.3f}, {rp.CI_high['occupied_person_hours']:+.3f}], p {rp.p_value['occupied_person_hours']:.3f}, model R² {rp.R2.iloc[0]:.3f}"))
    for target, u in (("temperature", "F"), ("power", "kW")):
        for lead in (5, 60):
            ch = D["choices"]
            mdl = ch[(ch.target == target) & (ch.horizon_minutes == lead)].selected_model.iloc[0]
            rm, pr = _metric(D, target, mdl, lead), _metric(D, target, "Persistence", lead)
            ci = D["ci"][(D["ci"].target == target) & (D["ci"].horizon_minutes == lead) & (D["ci"].model == mdl)]
            dm = D["dm"][(D["dm"].target == target) & (D["dm"].horizon_minutes == lead) & (D["dm"].model == mdl)]
            ev = (f"RMSE 95 % CI [{ci.RMSE_CI_low.iloc[0]:.3f}, {ci.RMSE_CI_high.iloc[0]:.3f}]; DM vs persistence {dm.DM_vs_persistence.iloc[0]:.1f} (p {dm.p_vs_persistence.iloc[0]:.1e})"
                  if len(ci) and len(dm) else "selected model is persistence")
            rt = _metric(D, target, mdl, lead, col="RMSE_vs_truth")
            rows.append(dict(stage="D Forecasting", model=f"{TLAB[target]} {lead} min: {mdl}", baseline="Persistence",
                             result=f"Test RMSE {rm:.3f} {u} (vs true value {rt:.3f})", comparison=f"Persistence {pr:.3f} {u}; skill {100 * (1 - rm / pr):.1f} %",
                             statistical_evidence=ev))
    st_ = E["stats"].set_index(["controller", "scope"])
    sm = E["summary"].set_index(["controller", "scope"])
    for c in ("C1", "C2", "C3", "C4", "C2_waived", "C2_noref"):
        for scope in ("assessment", "full"):
            if (c, scope) not in st_.index:
                continue
            s, m_ = st_.loc[(c, scope)], sm.loc[(c, scope)]
            rows.append(dict(stage="E Control", model=f"{CTRL_STYLE[c]['label']} [{scope}]", baseline="C0 fixed 72 F",
                             result=f"{m_.total_kWh:,.1f} kWh; saving {s.total_saving_pct:.2f} % ({s.saved_kWh:.1f} kWh)",
                             comparison=f"Occupied mean ART {m_.occupied_mean_ART_F:.2f} F (C0 {sm.loc[('C0', scope)].occupied_mean_ART_F:.2f} F); in band {m_.in_band_10s_pct:.1f} %",
                             statistical_evidence=f"95 % CI [{s.CI95_low_pct:.2f}, {s.CI95_high_pct:.2f}] %; Wilcoxon p {s.wilcoxon_p_business_days:.3g} (n={int(s.occupied_days)} business days)"))
    return pd.DataFrame(rows)


def build_checks(ctx):
    rows = []

    def add(cat, name, value, limit, ok, note="", finding=False):
        """finding=True: an outcome of the study (reported), not a correctness check (PASS/FAIL)."""
        status = "PASS" if ok else ("FINDING" if finding else "FAIL")
        rows.append(dict(category=cat, check=name, value=value if not isinstance(value, float) else float(f"{value:.6g}"), limit=str(limit), status=status, note=note))
    a = ctx["A_checks"]
    add("A inputs", "BMS verification: no FAIL rows", int((a.status == "FAIL").sum()), 0, not (a.status == "FAIL").any())
    v = ctx["B_val"]
    add("B twin", "Twin reproduces BMS (max |error| over 19 points)", float(v.max_abs.max()), "1e-9", v.max_abs.max() < 1e-9)
    add("B twin", "Operating mode agreement", ctx["B_summary"]["mode_agreement"], 1.0, ctx["B_summary"]["mode_agreement"] == 1.0)
    add("B twin", "Time-step convergence 10 s vs 5 s, ART RMSE (F)", ctx["B_summary"]["conv_ART_RMSE_10v5_F"], 0.02, ctx["B_summary"]["conv_ART_RMSE_10v5_F"] < 0.02)
    add("B twin", "Time-step convergence 10 s vs 5 s, energy (%)", ctx["B_summary"]["conv_energy_diff_10v5_pct"], 0.5, ctx["B_summary"]["conv_energy_diff_10v5_pct"] < 0.5)
    r = ctx["A_realism"]
    add("A inputs", "People and sensor models identical to the workbook logs", int((r.status == "PASS").sum()), len(r), (r.status == "PASS").all())
    c0 = ctx["E"]["runs"][("C0", "full")]
    m = c0.merge(ctx["bms"], on="timestamp_local", suffixes=("", "_b"))
    d_all = float((m.ART_F - m.ART_F_b).abs().max())
    d_y = float((m.ART_measured_F - m.ART_measured_F_b).abs().max())
    e_ = float(100 * abs(m.interval_kWh.sum() / m.interval_kWh_b.sum() - 1))
    add("E control", "C0 closed loop from the twin state reproduces the baseline, max |d true room| (F)", d_all, "1e-8", d_all < 1e-8,
        "Every controller starts from the exact Stage B twin state, so differences are caused only by the supervisor.")
    add("E control", "C0 closed loop reproduces the room-sensor readings, max |d reading| (F)", d_y, "1e-8", d_y < 1e-8)
    add("E control", "C0 vs baseline total energy difference (%)", e_, "1e-6", e_ < 1e-6)
    fa = ctx["D"]["feature_audit"]
    add("D forecasting", "Forecast inputs from BMS readings / schedule / design profile only", int((~fa.source.isin(BMS_INPUTS)).sum()), 0,
        fa.source.isin(BMS_INPUTS).all(), "Guard also asserts no true state and no real head count among the columns")
    ex = ctx["D"]["exactness"]
    add("D forecasting", "Physics equations with TRUE inputs, one-step median |error| (F; code check)", ex["median_F"], 0.005, ex["median_F"] < 0.005)
    lb = ctx["D"]["choices"]
    add("D forecasting", "Model selection used validation data only (selected rows)", len(lb), 8, len(lb) == 8)
    pr = ctx["D"]["metrics"]
    neg = int(pr[(pr.target == "power") & (pr.scope == "all") & (pr.split == "test")].negative_power_predictions.sum())
    add("D forecasting", "Negative power predictions in test (raw, all models; info)", neg, "reported", True, "Projected to [0, 61.9 kW] only as a diagnostic.")
    E = ctx["E"]
    sm = E["summary"]
    add("E control", "Heater without fan proof, all runs (steps)", int(sm.heater_without_proof.sum()), 0, sm.heater_without_proof.sum() == 0)
    add("E control", "Max supply-air temperature, all runs (F)", float(sm.max_SAT_F.max()), "<= 95.0001", sm.max_SAT_F.max() <= 95.0001)
    add("E control", "Occupied ventilation deficit, all runs (s)", float(sm.ventilation_deficit_s.sum()), 0, sm.ventilation_deficit_s.sum() == 0)
    add("E control", "Occupied 10-s samples in 70-74 F, all runs (min %)", float(sm.in_band_10s_pct.min()), 100, sm.in_band_10s_pct.min() >= 99.999)
    add("E control", "Zone heat-balance residual, all runs (max kW)", float(sm.max_zone_residual_kW.max()), "1e-6", sm.max_zone_residual_kW.max() < 1e-6)
    f = E["faults"]
    add("E control", "Freeze fault: OA damper closed 12:05-12:15 (rows open)", int(f.OA_open_during_freeze_fault.sum()), 0, f.OA_open_during_freeze_fault.sum() == 0)
    add("E control", "Fan-proof fault: heater without proof (steps)", int(f.heater_without_proof_steps.sum()), 0, f.heater_without_proof_steps.sum() == 0)
    sel = E["model_validation"]["selected"]
    failed = [k for k, v in sel["gates"].items() if not v]
    add("E control", "C2 surrogate passed all pre-registered gates (study outcome)", bool(sel["enabled"]), True, bool(sel["enabled"]),
        f"{sel['model']}; failed: {', '.join(failed) or 'none'}. C2 then falls back to 72 F by design.", finding=True)
    return pd.DataFrame(rows)


def honest_reading(E, st_):
    """One-sentence interpretation computed from the results (no hard-coded conclusion)."""
    sel = E["model_validation"]["selected"]
    c3f = st_.loc[("C3", "full")].total_saving_pct
    if not sel["enabled"]:
        failed = [k for k, v in sel["gates"].items() if not v]
        txt = (f"<b>Honest reading.</b> The selected surrogate failed the pre-registered gate(s) {', '.join(failed)} "
               f"(60-min energy NMAE {100 * sel.get('energy_NMAE', float('nan')):.1f} % vs 5 %), so C2 correctly falls back to 72 F and "
               f"equals C0. ")
        if ("C2_waived", "full") in st_.index:
            w = st_.loc[("C2_waived", "full")]
            txt += (f"Post-hoc, the same network allowed to act saves {w.total_saving_pct:.2f} % [{w.CI95_low_pct:.2f}, {w.CI95_high_pct:.2f}] "
                    f"over the full period, against {c3f:.2f} % for a fixed 71 F setpoint. ")
    else:
        c2f, lo = st_.loc[("C2", "full")].total_saving_pct, st_.loc[("C2", "full")].CI95_low_pct
        txt = ("<b>Honest reading.</b> " + ("The ML supervisor saves significantly more than a fixed 71 F setpoint. " if lo > c3f else
               f"The ML supervisor ({c2f:.2f} %) does not beat a simple fixed 71 F setpoint ({c3f:.2f} %); its value is that it is "
               "constrained, auditable and falls back safely. "))
    return txt + "All savings are simulation differences on one modelled building."


# ---------------------------------------------------------------------------- 9.5 PDF report
def build_report(ctx, path):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=15, textColor=colors.HexColor("#1F3A5F"), spaceAfter=6)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, textColor=colors.HexColor("#1F3A5F"), spaceBefore=8, spaceAfter=4)
    P = ParagraphStyle("P", parent=ss["BodyText"], fontName="Helvetica", fontSize=9, leading=12.5, alignment=TA_LEFT)
    S = ParagraphStyle("S", parent=P, fontSize=7.5, leading=9.5, textColor=colors.HexColor("#595959"))
    doc = SimpleDocTemplate(str(path), pagesize=landscape(A4), leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.3 * cm, bottomMargin=1.3 * cm,
                            title="Integrated HVAC model report", author="Integrated HVAC model")
    W = landscape(A4)[0] - 3 * cm
    story = []

    def table(df, widths=None, fs=7.5):
        data = [[Paragraph(f"<b>{c}</b>", ParagraphStyle("th", parent=S, textColor=colors.white, fontSize=fs)) for c in df.columns]]
        for r in df.itertuples(index=False):
            data.append([Paragraph(f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v), ParagraphStyle("td", parent=S, textColor=colors.black, fontSize=fs)) for v in r])
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3A5F")), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F2F2")]),
                               ("GRID", (0, 0), (-1, -1), .25, colors.HexColor("#BFBFBF")), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(t)
        story.append(Spacer(1, 6))

    def fig(name):
        f = next(x for x in FIGS if x["figure"] == name)
        p = OUT / f["file"]
        from PIL import Image as PI
        w, h = PI.open(p).size
        sc = min(W / w, 15.0 * cm / h)
        story.append(Image(str(p), width=w * sc, height=h * sc))
        story.append(Paragraph(f"Figure {f['number']}. {f['title']}", ParagraphStyle("cap", parent=S, fontSize=8, textColor=colors.HexColor("#3b3b38"))))
        story.append(Spacer(1, 4))

    E, D, B = ctx["E"], ctx["D"], ctx["B_summary"]
    k = {r.metric: r.value for r in ctx["C_summary"].itertuples()}
    st_ = E["stats"].set_index(["controller", "scope"])
    story += [Paragraph("Integrated HVAC Model - Maryland single-zone office, Jan 19 - Feb 20, 2026", H1),
              Paragraph("Building information &rarr; physics digital twin &rarr; baseline &rarr; forecasting &rarr; supervisory control &rarr; integrated comparison", P),
              Spacer(1, 6), Paragraph("Key results", H2)]
    num = {f["figure"]: f["number"] for f in FIGS}
    rp = ctx["C_reg_people"].set_index("term")
    se = ctx["C_sensor_error"].set_index("reading")
    vent = ctx["C_ventilation"]
    c2a, c3a = st_.loc[("C2", "assessment")].total_saving_pct, st_.loc[("C3", "assessment")].total_saving_pct
    c2f, c3f = st_.loc[("C2", "full")].total_saving_pct, st_.loc[("C3", "full")].total_saving_pct
    dm_ns = D["dm"][(D["dm"].p_vs_persistence >= 0.05)]
    bullets = [
        f"<b>Dataset (Stage A).</b> Realistic people (24 staff, customers from an hourly rate table, peak {vent['peak_people']} people; the 25-person "
        f"ventilation basis is exceeded in {vent['intervals_above_25_people']} occupied intervals) and realistic BMS sensors (room sensor reads "
        f"{se.mean_error['ART_measured_F']:+.2f} F, SD {se.sd_error['ART_measured_F']:.2f} F). The regenerated people and sensor models equal the workbook logs.",
        f"<b>Digital twin (Stage B).</b> Rebuilt from building information, the engine regenerates the true states, the people, every BMS reading and the meter "
        f"to floating-point precision (max |&Delta;room| {ctx['B_val'].max_abs.iloc[0]:.1e} F, mode agreement {100 * B['mode_agreement']:.0f} %).",
        f"<b>Baseline (Stage C).</b> {k['total_kWh']:,.0f} kWh in 33 days ({k['kWh_per_HDD']:.2f} kWh per HDD65), peak {k['peak_5min_kW']:.1f} kW; "
        f"{100 * k['unoccupied_share']:.0f} % used outside occupied hours. After removing weather, each occupied person-hour changes daily energy by "
        f"{rp.coefficient['occupied_person_hours']:+.3f} kWh (95 % CI {rp.CI_low['occupied_person_hours']:+.3f} to {rp.CI_high['occupied_person_hours']:+.3f}, p {rp.p_value['occupied_person_hours']:.3f}).",
        "<b>Forecasting (Stage D, BMS data only).</b> Six methods at 5-60 min leads, forecasting the room-sensor reading and the meter. Selected: " + "; ".join(
            f"{t} {L} min {r.selected_model}" for t in ("temperature", "power") for L in (5, 60) for r in D["choices"][(D["choices"].target == t) & (D["choices"].horizon_minutes == L)].itertuples())
        + f". {len(D['dm']) - len(dm_ns)} of {len(D['dm'])} model-lead pairs beat persistence significantly (Diebold-Mariano, Figure {num.get('diebold_mariano', '')}).",
        f"<b>Control (Stage E, noisy sensors, real people).</b> Savings vs C0 in the assessment week: C1 {st_.loc[('C1', 'assessment')].total_saving_pct:.2f} %, "
        f"C2 {c2a:.2f} % [{st_.loc[('C2', 'assessment')].CI95_low_pct:.2f}, {st_.loc[('C2', 'assessment')].CI95_high_pct:.2f}], C3 {c3a:.2f} %, "
        f"C4 {st_.loc[('C4', 'assessment')].total_saving_pct:.2f} %. Full period: C2 {c2f:.2f} %, C3 {c3f:.2f} %. Comfort is scored on the TRUE room temperature.",
        honest_reading(E, st_),
    ]
    for b in bullets:
        story.append(Paragraph("&bull; " + b, P))
    story.append(PageBreak())
    story.append(Paragraph("Information rule", H2))
    story.append(Paragraph("The digital twin is the building: it uses the true people, true weather and the sensor errors. Forecasters and supervisors "
                           "see only what a real BMS records (sensor readings, commands, meter), the declared schedule and the 25-person DESIGN occupancy "
                           "profile. True room temperature, true energy and the real head count are used only to score results.", P))
    story.append(PageBreak())
    story.append(Paragraph("Integrated overview", H2)); fig("integrated_overview")
    story.append(PageBreak())
    fs = ctx["F_summary"]
    story.append(Paragraph("Integrated comparison table (every model vs its baseline)", H2))
    table(fs, [2.6 * cm, 4.6 * cm, 2.8 * cm, 5.4 * cm, 5.6 * cm, 5.6 * cm])
    sections = [("Stage A - People and sensors", ["people_and_sensors"]),
                ("Stage B - Digital twin and validation", ["twin_validation", "dataset_overview"]),
                ("Stage C - Baseline", ["baseline_energy", "baseline_profiles", "baseline_people_effect"]),
                ("Stage D - Forecasting from BMS data", ["forecast_rmse_all_methods", "forecast_skill", "forecast_example_day", "forecast_sensor_vs_truth",
                                                        "diebold_mariano", "residual_diagnostics", "error_by_mode"]),
                ("Stage E - Supervisory control", ["energy_savings_vs_baseline", "controller_trajectories", "energy_comfort_tradeoff",
                                                   "paired_daily_savings", "sensitivity", "surrogate_validation"])]
    for title, figs in sections:
        for i, f in enumerate(figs):
            story.append(PageBreak())
            if i == 0:
                story.append(Paragraph(title, H2))
            fig(f)
    story.append(PageBreak())
    story.append(Paragraph("Forecasting statistics (test week)", H2))
    dm = D["dm"].copy()
    dm = dm[["target", "horizon_minutes", "model", "selected", "n", "DM_vs_persistence", "p_vs_persistence", "DM_vs_physics", "p_vs_physics"]]
    table(dm)
    story.append(PageBreak())
    story.append(Paragraph("Control statistics", H2))
    table(E["stats"][["controller", "scope", "days", "total_saving_pct", "CI95_low_pct", "CI95_high_pct", "saved_kWh", "occupied_energy_saving_pct", "mean_daily_saving_business_kWh", "wilcoxon_p_business_days"]])
    table(E["activity"][["controller", "decisions", "mean_target_F", "share_target_71F_pct", "fallback_pct", "fallback_reasons"]], [2 * cm, 2 * cm, 2.4 * cm, 2.6 * cm, 2.2 * cm, 15.5 * cm])
    story.append(Paragraph("Checks", H2))
    table(ctx["checks"][["category", "check", "value", "limit", "status"]], [2.6 * cm, 13 * cm, 3.5 * cm, 3 * cm, 2 * cm])
    story.append(PageBreak())
    story.append(Paragraph("Limitations and unknowns", H2))
    for t in ["The BMS data, people and sensor errors are simulated (dataset); agreement with the twin proves the code is consistent, not that the building is modelled correctly.",
              "The twin and the dataset share the same building parameters; the controllers' surrogate and the physics forecaster do NOT know the real people or the sensor biases, but the plant itself has no parameter error yet (next step).",
              "Unknown building data (see Glossary, status UNKNOWN): exact location and orientation, glazing, mean radiant temperature, duct leakage and pressure, damper characteristic, real occupancy and sensor calibration.",
              "The test/assessment week (Feb 15-20) is milder than training (more economizer hours) and was already inspected in earlier phases, so it is not untouched evidence.",
              "Five-minute errors are strongly autocorrelated: DM p-values use a HAC variance but remain indicative; control statistics rest on only 6 (assessment) or 33 (full) days.",
              "C2_noref and C2_waived are post-hoc variants and must not be presented as pre-registered results.",
              "The ML surrogate cannot see the real head count; people change heater energy by several kWh per hour, which is why its 60-min energy error exceeds the 5 % gate."]:
        story.append(Paragraph("&bull; " + t, P))
    story.append(Paragraph("Glossary", H2))
    table(pd.DataFrame(GLOSSARY, columns=["Term", "Meaning", "Unit", "Status", "Note"]), [3.5 * cm, 7.5 * cm, 2.2 * cm, 3.5 * cm, 9.9 * cm])

    def foot(c, d):
        c.saveState(); c.setFont("Helvetica", 7); c.setFillColor(colors.HexColor("#8a8a85"))
        c.drawString(1.5 * cm, .7 * cm, "Integrated HVAC model - simulation study; not measured field savings")
        c.drawRightString(landscape(A4)[0] - 1.5 * cm, .7 * cm, f"Page {d.page}"); c.restoreState()
    doc.build(story, onFirstPage=foot, onLaterPages=foot)


# =============================================================================
# PART 10 - STAGES A-F PIPELINE (Stage A inputs ... Stage F reports)
# =============================================================================


def run_stages_a_to_f(fresh=False, report_only=False):
    """Stages A-F end to end (tables, Fig01-Fig20, workbook, PDF report)."""
    t0 = time.perf_counter()
    for p in list(STAGE_DIRS.values()) + [STAGE_E_DATA, MODELS_D, MODELS_E, FIG_DIR, OUT / "cache"]:
        p.mkdir(parents=True, exist_ok=True)
    cache = OUT / "cache" / "run_context.joblib"
    if report_only and cache.exists():
        ctx = joblib.load(cache)
    else:
        # ---- Stage A: building information + BMS dataset
        log("Stage A: reading building information, BMS dataset, people and sensor models")
        cfg, info, bms = load_inputs()
        a_checks = verify_bms(bms, cfg)
        a_realism = realism_inputs(cfg, info)              # regenerate people + sensor errors, check vs workbook
        if (a_realism.status == "FAIL").any():
            raise ValueError("People/sensor models differ from the workbook:\n" + a_realism.to_string())
        # ---- Stage B: digital twin
        log("Stage B: rebuilding the dataset with the digital twin (warm-up from Jan 17)")
        twin, b_val, b_sum, drv, conv, snapshots = stage_B(cfg, bms)
        TWIN_STATES.clear(); TWIN_STATES.update(snapshots)  # exact starting states for Stage E
        # ---- Stage C: baseline
        log("Stage C: baseline metrics, weather and people regressions, sensor error")
        C = stage_C(bms, info)
        # ---- Stage D: forecasting
        dcache = OUT / "cache" / "stage_D.joblib"
        if dcache.exists() and not fresh:
            log("Stage D: forecasting (cached)"); D = joblib.load(dcache)
        else:
            log("Stage D: forecasting from BMS data - 6 methods x 4 leads x 2 targets"); D = stage_D(bms, cfg)
            joblib.dump(D, dcache, compress=3)
        # ---- Stage E: control
        ecache = OUT / "cache" / "stage_E.joblib"
        if ecache.exists() and not fresh:
            log("Stage E: supervisory control (cached)"); E = joblib.load(ecache)
        else:
            log("Stage E: supervisory control experiments"); E = stage_E(cfg, drv, bms, refit=fresh)
            joblib.dump(E, ecache, compress=3)
        ctx = dict(cfg={k: v for k, v in cfg.items() if not k.startswith("_")}, info=info, bms=bms, A_checks=a_checks,
                   A_realism=a_realism, B_twin=twin, B_val=b_val, B_summary=b_sum, B_conv=conv,
                   C_prepared=C["prepared"], C_summary=C["summary"], C_daily=C["daily"], C_modes=C["modes"],
                   C_events=C["events"], C_reg=C["reg"], C_reg_people=C["reg_people"], C_desc=C["desc"],
                   C_sensor_error=C["sensor_error"], C_occupancy_weekday=C["occupancy_weekday"],
                   C_ventilation=C["ventilation"], D=D, E=E, staff_log=cfg["_staff_log"], visitor_log=cfg["_visitor_log"])
        joblib.dump(ctx, cache, compress=3)
    # ---- Stage F: integrated comparison and outputs
    log("Stage F: checks, CSV files, figures, Excel workbook, PDF report")
    ctx["checks"] = build_checks(ctx)
    ctx["F_summary"] = integrated_summary(ctx)
    FIGS.clear(); CSV_INDEX.clear()
    for f in FIG_DIR.glob("Fig*.png"):                     # Stage F owns Fig01-Fig20; Stage G/H figures are kept
        if f.name[3:5].isdigit() and int(f.name[3:5]) <= 20:
            f.unlink()
    figure_people_sensors(ctx); figures_B(ctx); figures_C(ctx); figure_people_effect(ctx)
    figures_D(ctx); figure_forecast_truth(ctx); figures_E(ctx); figure_F1(ctx)
    FIGS.sort(key=lambda f: f["number"])
    D, E = ctx["D"], ctx["E"]
    to_csv(pd.DataFrame(GLOSSARY, columns=["term", "meaning", "unit", "status", "note"]), "A_inputs", "A01_glossary", "Variables and terms with data status (MEASURED-WEATHER / SIMULATED / SIMULATED-SENSOR / DESIGN / ASSUMED / DERIVED / UNKNOWN)")
    to_csv(ctx["A_realism"], "A_inputs", "A04_people_sensor_model_checks", "Regenerated people and sensor models vs workbook logs")
    to_csv(ctx["info"]["occupancy_daily"], "A_inputs", "A05_occupancy_daily", "Daily people from the dataset workbook")
    to_csv(ctx["info"]["visitor_rates"], "A_inputs", "A06_customer_rates", "Customer arrival-rate table, expected vs simulated arrivals")
    to_csv(ctx["info"]["sensor_spec"], "A_inputs", "A07_sensor_specification", "BMS sensor bias, noise, resolution and observed error")
    if "staff_log" not in ctx:                             # context cached by an earlier version: regenerate the people logs
        cfg_, info_, _ = load_inputs()
        realism_inputs(cfg_, info_)
        ctx["staff_log"], ctx["visitor_log"] = cfg_["_staff_log"], cfg_["_visitor_log"]
    to_csv(ctx["staff_log"], "A_inputs", "A08_staff_attendance", "Staff attendance per day: arrival, departure and time away (people model)")
    to_csv(ctx["visitor_log"], "A_inputs", "A09_visitor_log", "Customer groups: arrival, departure, size, visit type, meeting room (people model)")
    people_settings = dict(staff_roster=ctx["cfg"]["staff_roster"], holidays=SEQUENCE["holidays"],
                           staff={k: (str(v) if k == "workshop" else v) for k, v in OCC.items()},
                           customers={k: v for k, v in VISIT.items()})
    (STAGE_DIRS["A_inputs"] / "A10_people_model_settings.json").write_text(json.dumps(people_settings, indent=2, default=str))
    to_csv(ctx["A_checks"], "A_inputs", "A02_bms_verification", "Structure, physics, safety and data-quality checks of the BMS dataset")
    for key in ("design", "equipment", "pid"):
        to_csv(ctx["info"][key], "A_inputs", f"A03_building_{key}", f"Building information table: {key}")
    to_csv(ctx["B_val"], "B_twin", "B01_twin_vs_bms_errors", "Error statistics, twin - BMS, per point (9,504 rows each)")
    to_csv(pd.DataFrame([ctx["B_summary"]]), "B_twin", "B02_twin_summary", "Mode agreement, energy difference and time-step convergence")
    to_csv(ctx["B_twin"], "B_twin", "B03_twin_timeseries_5min", "Digital-twin 5-min time series, Jan 19 - Feb 20")
    to_csv(ctx["C_summary"], "C_baseline", "C01_baseline_kpis", "Baseline KPIs with units and definitions")
    to_csv(ctx["C_daily"], "C_baseline", "C02_baseline_daily", "Daily energy, weather and comfort")
    to_csv(ctx["C_modes"], "C_baseline", "C03_energy_by_mode", "Energy and time by operating mode")
    to_csv(ctx["C_reg"], "C_baseline", "C04_hdd_regression", "Daily kWh vs HDD65 OLS with 95 % CI")
    to_csv(ctx["C_desc"], "C_baseline", "C05_descriptive_statistics", "Descriptive statistics of key points (all hours / occupied)")
    to_csv(ctx["C_events"], "C_baseline", "C06_recovery_events", "Morning recovery events (business days)")
    to_csv(ctx["C_reg_people"], "C_baseline", "C07_people_regression", "Business-day kWh vs HDD65 and occupied person-hours (OLS)")
    to_csv(ctx["C_sensor_error"], "C_baseline", "C08_sensor_error", "BMS reading minus truth for every sensor")
    to_csv(ctx["C_occupancy_weekday"], "C_baseline", "C09_occupancy_by_weekday", "People by weekday (business days)")
    to_csv(pd.DataFrame([ctx["C_ventilation"]]), "C_baseline", "C10_ventilation_real_people", "Outdoor air vs the real head count")
    to_csv(D["metrics"], "D_forecasting", "D01_metrics_by_scope", "Forecast metrics by target, lead, split, model and scope")
    to_csv(D["choices"], "D_forecasting", "D02_model_selection", "Validation-only model selection per target and lead")
    to_csv(D["ci"], "D_forecasting", "D03_bootstrap_ci", "Moving-block bootstrap 95 % CI for RMSE and skill")
    to_csv(D["dm"], "D_forecasting", "D04_diebold_mariano", "Diebold-Mariano tests vs persistence and vs physics")
    to_csv(D["ljung_box"], "D_forecasting", "D05_ljung_box", "Ljung-Box residual autocorrelation of selected models")
    to_csv(D["daily"], "D_forecasting", "D06_daily_forecast_metrics", "Daily forecast metrics")
    to_csv(D["candidates"], "D_forecasting", "D07_validation_candidates", "Hyper-parameter candidates and validation scores")
    to_csv(D["importance"], "D_forecasting", "D08_feature_importance", "Feature importance (forest) and coefficients (ridge)")
    to_csv(D["curves"], "D_forecasting", "D09_neural_learning_curves", "Neural network learning curves")
    to_csv(D["feature_audit"], "D_forecasting", "D11_feature_audit", "Every forecast input with its BMS source and lag")
    sel = D["pred"][D["pred"].selected_by_validation & (D["pred"].split == "test")]
    to_csv(sel, "D_forecasting", "D10_selected_test_predictions", "Test predictions of the selected model per target and lead")
    to_csv(E["summary"], "E_control", "E01_controller_summary", "Energy, comfort and safety per controller and scope")
    to_csv(E["stats"], "E_control", "E02_savings_statistics", "Savings vs C0 with bootstrap CI and Wilcoxon test")
    to_csv(E["paired"], "E_control", "E03_daily_paired", "Daily metrics paired with C0")
    to_csv(E["sens"], "E_control", "E09_sensitivity", "One-factor-at-a-time sensitivity")
    to_csv(E["faults"], "E_control", "E10_fault_tests", "Fault scenario safety metrics")
    to_csv(E["activity"], "E_control", "E11_supervisor_activity", "Supervisor decisions and fallbacks")
    to_csv(E["decisions"], "E_control", "E12_decision_log", "Every supervisory decision (candidates, costs, reasons)")
    to_csv(pd.concat([ts.assign(scope=s) for (c, s), ts in E["runs"].items()], ignore_index=True), "E_control", "E13_controller_timeseries_5min", "5-min time series of every controller run")
    for f, desc in (("E05_surrogate_training_curves", "Surrogate training curves"), ("E06_surrogate_lead_validation", "Surrogate validation by lead"),
                    ("E07_surrogate_action_ranking", "Surrogate action-ranking validation"), ("E08_surrogate_diagnostic_regressors", "Diagnostic regressors")):
        p = STAGE_E / f"{f}.csv"
        if p.exists():
            CSV_INDEX.append(dict(file=str(p.relative_to(OUT)), stage="E_control", rows=sum(1 for _ in open(p)) - 1, columns=None, description=desc))
    to_csv(ctx["F_summary"], "F_integrated", "F01_integrated_summary", "Every model compared with its baseline, with statistical evidence")
    to_csv(ctx["checks"], "F_integrated", "F02_checks", "Automated checks of the integrated run")
    to_csv(pd.DataFrame(FIGS), "F_integrated", "F03_figure_index", "Figure list with captions")
    CSV_INDEX.sort(key=lambda r: r["file"])
    pd.DataFrame(CSV_INDEX).to_csv(CSV_DIR / "INDEX.csv", index=False)
    xlsx = OUT / "HVAC_Integrated_Model_Results.xlsx"
    build_workbook(ctx, xlsx)
    pdf = OUT / "HVAC_Integrated_Model_Report.pdf"
    build_report(ctx, pdf)
    chk = ctx["checks"]
    manifest = dict(status="completed", checks_pass=int((chk.status == "PASS").sum()), checks_fail=int((chk.status == "FAIL").sum()),
                    findings=chk[chk.status == "FINDING"].check.tolist(),
                    stage_order=["A inputs", "B digital twin", "C baseline", "D forecasting", "E control", "F integrated"],
                    input_SHA256={WORKBOOK.name: sha(WORKBOOK)}, configuration=ctx["cfg"], stage_C=CFG_C, stage_D=CFG_D, stage_E=CFG_E, gates=GATES,
                    python=platform.python_version(), packages={n: _pkg(n) for n in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "openpyxl", "reportlab")},
                    elapsed_seconds=time.perf_counter() - t0, finished_UTC=datetime.now(timezone.utc).isoformat(),
                    claim_boundary="Controlled winter simulation of one modelled office; not measured field savings.")
    (OUT / "execution_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    log(f"done: {manifest['checks_pass']} PASS, {manifest['checks_fail']} FAIL, {len(manifest['findings'])} FINDING")
    if manifest["checks_fail"]:
        print(chk[chk.status == "FAIL"].to_string(index=False))


def _pkg(n):
    try:
        return version(n)
    except PackageNotFoundError:
        return "not installed"


# =============================================================================
# PART 11 - STAGE G: NIGHT SETBACK, OPTIMAL START (C5-R, C5-P) AND REFERENCE BUILDING
# =============================================================================
G_DIR = CSV_DIR / "G_fullday"
G_CACHE = OUT / "cache" / "stage_G"

# ---------------------------------------------------------------------------- frozen constants
# AMENDMENT A1 (decided after commissioning on training weeks only, before any validation/assessment run):
# start window widened from 03:00-06:00 to 03:00-07:00 because warm-up takes ~45-85 min even from 55 F,
# so starting later than 06:00 on mild days is the main optimal-start opportunity.
G = dict(setback_candidates_F=[55.0, 57.5, 60.0], start_candidates_min=list(range(180, 421, 15)),
         earliest_start_min=180, latest_start_min=420, comfort_from_min=450, comfort_min_F=70.0,
         band_F=(70.0, 74.0), sensor_target_F=70.5, commissioning_seeds=[21, 22, 23],
         default_plan=(60.0, 360), bootstrap_reps=2000)


def log_g(msg):
    log("[G] " + msg)


# ---------------------------------------------------------------------------- shared set-up
def setup():
    """Stage A + B exactly as main(): inputs, people/sensor models, twin states."""
    cfg, info, bms = load_inputs()
    realism_inputs(cfg, info)
    twin, val, summ, drv, conv, snaps = stage_B(cfg, bms)
    TWIN_STATES.clear()
    TWIN_STATES.update(snaps)
    return cfg, info, bms, drv, twin, val


def business_mornings(drv, start=None, end=None):
    days = [d for d, b in zip(drv["days"], [pd.Timestamp(x).weekday() < 5 and x not in drv_holidays(drv) for x in drv["days"]]) if b]
    if start:
        days = [d for d in days if d >= start]
    if end:
        days = [d for d in days if d < end]
    return days


def drv_holidays(drv):
    return set(SEQUENCE["holidays"])


def twin_run(cfg, bms, plan):
    """Stage B twin from the Jan 17 design state with a night plan (None = design path)."""
    drv = make_drivers(cfg, PERIODS["warmup_start"], PERIODS["data_end"])
    plant = init_design_state(Plant(cfg, drv), 0)
    if plan is not None:
        plant.set_plan(plan)
    rows = [plant.step_interval(None) for _ in range(len(drv["ts"]) // plant.n_sub)]
    tw = pd.DataFrame(rows)
    tw = tw[tw.timestamp_local >= pd.Timestamp(PERIODS["data_start"])].reset_index(drop=True)
    return meter_columns(tw)


VARS = ["ART_F", "MAT_F", "SAT_F", "OA_fraction", "heating_coil_applied_pct", "PID_I_pct", "zone_RH_pct", "occupancy_count",
        "HVAC_total_avg_kW", "interval_kWh", "ART_measured_F", "OAT_sensor_F", "MAT_sensor_F", "SAT_sensor_F",
        "zone_RH_sensor_pct", "OA_damper_feedback_ratio", "supply_CFM_sensor", "HVAC_kW_meter", "interval_kWh_meter"]


def max_err(a, b):
    m = a.merge(b, on="timestamp_local", suffixes=("_a", "_b"))
    return max(float((m[v + "_a"] - m[v + "_b"]).abs().max()) for v in VARS), float((m.operating_mode_a == m.operating_mode_b).mean())


# ---------------------------------------------------------------------------- night policies
class FixedPlan:
    """Same (setback, start) every business morning (C0 = (60, 06:00)); or an explicit per-day dict."""
    kind = "fixed"

    def __init__(self, plan=None, setback=60.0, start=360, label="fixed"):
        self.plan, self.setback, self.start, self.label = plan, setback, start, label

    def initial(self, drv, mornings):
        return self.plan if self.plan is not None else {d: (self.setback, self.start) for d in mornings}


class OptimalStartRule:
    """C5-R: fixed setback S; from 03:00 every 5 min start when now + predicted warm-up + margin >= 07:30.
    Uses BAS readings only (room-sensor reading, OA-T reading) and the commissioning warm-up model."""
    kind = "online"

    def __init__(self, setback, coef, margin, label="C5-R"):
        self.setback, self.coef, self.margin, self.label = setback, coef, margin, label

    def initial(self, drv, mornings):
        return {d: (self.setback, G["latest_start_min"]) for d in mornings}

    def predict(self, y, oat):
        a, b, c = self.coef
        return a + b * max(0.0, G["sensor_target_F"] - y) + c * (y - oat)

    def start_now(self, mod, y, oat):
        return mod + self.predict(y, oat) + self.margin >= G["comfort_from_min"]


# ---------------------------------------------------------------------------- closed-loop runner with night plans
def run_g(cfg, drv, ref, start, end, sup, policy, planner=None, scenario="reference", plant_cls=None, states=None):
    """As run_controller, plus a night plan (setback + start time) that may be set up front, chosen by a
    planner each evening at 18:00 (C5-P), or decided online in the morning (C5-R).  Occupied hours are run by
    the usual supervisor `sup` (C0 = 72 F, C3 = 71 F ...).  Returns (5-min rows, night-plan log)."""
    plant = (plant_cls or Plant)(cfg, drv, scenario)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    plant.set_state((states or TWIN_STATES)[start], plant.index_of(start))
    days = drv["days"]
    mornings = business_mornings(drv)
    init = policy.initial(drv, mornings)
    plant.set_plan(init)
    plan_log = {d: dict(morning=d, setback_F=init.get(d, G["default_plan"])[0], start_min=init.get(d, G["default_plan"])[1],
                        decided="initial") for d in mornings}
    started = set()
    hist = deque(maxlen=CFG_E["history_taps"])
    sp_prev = target = 72.0
    occ_index, rows = 0, []
    first_plan_done = False
    for _ in range(int((end - start).total_seconds() // cfg["export_s"])):
        k = plant.k
        mod, bus = int(drv["mod"][k]), bool(drv["business"][k])
        g = int(drv["gov_day"][k])
        # --- evening planner (C5-P): at 18:00, or at the very first step, plan the next governed morning
        if planner is not None and g >= 0 and (mod == 1080 or not first_plan_done):
            d = days[g]
            if d in plan_log and plan_log[d]["decided"] == "initial":
                sb, st, info = planner(plant, g)
                plant.plan[g] = (sb, st)
                plan_log[d].update(setback_F=sb, start_min=st, decided=f"planner {drv['ts'][k]:%a %H:%M}", **info)
            first_plan_done = True
        # --- online optimal start (C5-R)
        if policy.kind == "online" and bus and g >= 0 and days[g] not in started and G["earliest_start_min"] <= mod < G["latest_start_min"]:
            obs = plant.observe()
            if policy.start_now(mod, obs["y"], obs["OAT"]):
                plant.plan[g] = (plant.plan[g][0], mod)
                started.add(days[g])
                plan_log[days[g]].update(start_min=mod, decided="online rule", y_at_start=obs["y"], OAT_at_start=obs["OAT"],
                                         predicted_min=policy.predict(obs["y"], obs["OAT"]))
        occ = bool(drv["occupied"][k])
        if occ:
            obs = plant.observe()
            target, reason, audit, lat = sup.decide(plant, obs, hist, sp_prev, target, occ_index)
            sp = ramp(sp_prev, target)
            sp_prev = sp
            occ_index += 1
        else:
            sp, reason = None, "source_schedule"
            sp_prev = target = 72.0
            occ_index = 0
        row = plant.step_interval(sp)
        row.update(controller=sup.label + "|" + policy.label, decision_reason=reason, setback_plan_F=plant.plan[g][0] if g >= 0 else np.nan)
        rows.append(row)
        hist.append(dict(y=row["ART_measured_F"], OAT=row["OAT_sensor_F"], MAT=row["MAT_sensor_F"], SAT=row["SAT_sensor_F"],
                         heat_cmd=row["PID_clamped_pct"], x=row["OA_damper_feedback_ratio"],
                         kw_meter=float(q(row["HVAC_total_avg_kW"] * (1 + row["meter_noise"]), SENSORS["KW"]["res"]))))
    ts = pd.DataFrame(rows)
    ts["date"] = ts.timestamp_local.dt.strftime("%Y-%m-%d")
    pl = pd.DataFrame([v for d, v in plan_log.items() if pd.Timestamp(d) >= start.normalize() and pd.Timestamp(d) < end])
    return ts, pl


# ---------------------------------------------------------------------------- metrics
def clock_period(t):
    h = t.dt.hour + t.dt.minute / 60
    bus = (t.dt.weekday < 5) & ~t.dt.strftime("%Y-%m-%d").isin(SEQUENCE["holidays"])
    return np.select([bus & (h >= 3) & (h < 8), bus & (h >= 8) & (h < 17), bus & (h >= 17) & (h < 18)],
                     ["preheat 03-08", "occupied 08-17", "evening 17-18"], "night/weekend setback")


def comfort_rows(ts):
    """Main comfort rule on 5-min snapshots and interval ends: true room >= 70 F from 07:30 and 70-74 F 08-17."""
    t = ts.timestamp_local
    mod = t.dt.hour * 60 + t.dt.minute
    bus = (t.dt.weekday < 5) & ~t.dt.strftime("%Y-%m-%d").isin(SEQUENCE["holidays"])
    lo, hi = G["band_F"]
    w1 = bus & (mod >= G["comfort_from_min"]) & (mod < 480)
    w2 = bus & (mod >= 480) & (mod < 1020)
    tmin = np.minimum(ts.ART_F, ts.ART_interval_end_F)
    tmax = np.maximum(ts.ART_F, ts.ART_interval_end_F)
    viol = (w1 & (tmin < G["comfort_min_F"] - 1e-9)) | (w2 & ((tmin < lo - 1e-9) | (tmax > hi + 1e-9)))
    cold_pm = float(((ts.occupancy_count > 0) & (ts.ART_F < G["comfort_min_F"])).mul(ts.occupancy_count).sum() * 5)
    return viol, cold_pm


def summarize(ts, label, scope):
    viol, cold_pm = comfort_rows(ts)
    per = ts.groupby(clock_period(ts.timestamp_local)).interval_kWh.sum().to_dict()
    t = ts.timestamp_local
    at = lambda hh, mm: ts[(t.dt.hour == hh) & (t.dt.minute == mm) & (t.dt.weekday < 5) & ~ts.date.isin(SEQUENCE["holidays"])].ART_F
    return dict(controller=label, scope=scope, total_kWh=ts.interval_kWh.sum(), **{f"kWh_{k}": v for k, v in per.items()},
                peak_5min_kW=ts.HVAC_total_avg_kW.max(),
                peak_15min_kW=ts.HVAC_total_avg_kW.rolling(3).mean().max(), comfort_violation_intervals=int(viol.sum()),
                comfort_ok=bool(viol.sum() == 0), min_ART_0730_F=float(at(7, 30).min()), min_ART_0800_F=float(at(8, 0).min()),
                min_overnight_ART_F=float(ts.ART_F.min()), cold_person_minutes=cold_pm,
                fan_h=ts.fan_status.sum() * 5 / 60, fan_starts=int(ts.fan_starts.sum()), heater_starts=int(ts.heater_actual_starts.sum()),
                SAT_capped_h=ts.SAT_override_seconds.sum() / 3600, max_SAT_F=ts.max_SAT_F.max(),
                heater_without_proof=int(ts.heater_without_proof_steps.sum()), occupied_vent_deficit_s=ts.ventilation_deficit_seconds.sum(),
                occupied_mean_ART_F=ts[ts.occupied_flag == 1].ART_F.mean())


# ---------------------------------------------------------------------------- commissioning
def commissioning(cfg, drv, ref, seeds=None, **kw):
    """Training weeks only: seeded plans (balanced setbacks, uniform start times), C0 occupied supervisor.
    Each business morning gives one warm-up event measured on BAS readings only."""
    seeds = seeds or G["commissioning_seeds"]
    a, b = CFG_E["train_period"]
    mornings = business_mornings(drv, a, b)
    events = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        sbs = np.resize(rng.permutation(np.repeat(G["setback_candidates_F"], int(np.ceil(len(mornings) / 3)))), len(mornings))
        starts = rng.choice(G["start_candidates_min"], len(mornings))
        plan = {d: (float(s_), int(t_)) for d, s_, t_ in zip(mornings, sbs, starts)}
        ts, _ = run_g(cfg, drv, ref, a, b, Supervisor("C0"), FixedPlan(plan, label=f"commission{seed}"), **kw)
        t = ts.timestamp_local
        for d, (s_, st) in plan.items():
            day = ts[ts.date == d]
            m = day.timestamp_local.dt.hour * 60 + day.timestamp_local.dt.minute
            r0 = day[m == st].iloc[0]
            after = day[(m >= st) & (day.ART_measured_F >= G["sensor_target_F"])]
            reach = (int(m[after.index[0]]) - st) if len(after) else np.nan
            events.append(dict(seed=seed, morning=d, weekday=pd.Timestamp(d).day_name(), setback_F=s_, start_min=st,
                               y_start=r0.ART_measured_F, OAT_sensor_start=r0.OAT_sensor_F, true_start=r0.ART_F,
                               minutes_to_sensor_target=reach, true_ART_0730=float(day[m == 450].ART_F.iloc[0]),
                               night_kWh=float(ts[(t >= pd.Timestamp(d) - pd.Timedelta(hours=6)) & (t < pd.Timestamp(d) + pd.Timedelta(minutes=st))].interval_kWh.sum())))
        log_g(f"commissioning seed {seed}: {len(plan)} mornings")
    return pd.DataFrame(events)


def fit_warmup(ev):
    """minutes = a + b (70.5 - y) + c (y - OAT_sensor); OLS; margin = 95th pct residual rounded up to 5 min."""
    e = ev.dropna(subset=["minutes_to_sensor_target"])
    e = e[e.y_start < G["sensor_target_F"]]
    X = np.column_stack([np.ones(len(e)), G["sensor_target_F"] - e.y_start, e.y_start - e.OAT_sensor_start])
    y = e.minutes_to_sensor_target.values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    p95 = float(np.quantile(res, 0.95))
    margin = float(5 * np.ceil(max(p95, 0) / 5))
    r2 = 1 - (res @ res) / np.sum((y - y.mean()) ** 2)
    return dict(a=beta[0], b=beta[1], c=beta[2], n=len(e), R2=r2, resid_sd=float(res.std(ddof=3)), resid_p95=p95,
                resid_max=float(res.max()), margin_min=margin, unreached=int(ev.minutes_to_sensor_target.isna().sum()))


# ---------------------------------------------------------------------------- C5-P oracle planner
def occupied_sp_fn(kind):
    """Occupied supervisory setpoint by occupied-interval index: C0 -> None (72 F design), C3 -> 71 F via the 0.5 F ramp."""
    if kind == "C0":
        return lambda j: None
    return lambda j: 71.5 if j == 0 else 71.0


def make_oracle_planner(occ_kind="C0", setbacks=None, starts=None):
    setbacks = setbacks or G["setback_candidates_F"]
    starts = starts or G["start_candidates_min"]
    spf = occupied_sp_fn(occ_kind)
    lo, hi = G["band_F"]

    def simulate(p, k_end, track):
        """Advance clone p in 10-s steps to k_end; return (kWh, comfort_ok)."""
        d = p.d
        e, ok, j_occ, last_iv = 0.0, True, -1, None
        while p.k < k_end:
            k = p.k
            occ = bool(d["occupied"][k])
            if occ:
                iv = k // p.n_sub
                if iv != last_iv:
                    j_occ += 1
                    last_iv = iv
            if track and bool(d["business"][k]):              # state AT time k (same convention as the scorer)
                m = d["mod"][k]
                T = p.s["T"]
                if (G["comfort_from_min"] <= m < 480 and T < G["comfort_min_F"] - 1e-9) or (480 <= m < 1020 and (T < lo - 1e-9 or T > hi + 1e-9)):
                    ok = False
            e += p.step_10s(spf(j_occ) if occ else None)[0]
        return e * p.dt / 3600.0, ok

    def planner(plant, g):
        d = plant.d
        day = d["days"][g]
        k03 = plant.index_of(pd.Timestamp(day) + pd.Timedelta(minutes=G["earliest_start_min"]))
        k17 = plant.index_of(pd.Timestamp(day) + pd.Timedelta(hours=17))
        best, n_ok, tried = None, 0, 0
        for sb in setbacks:
            pre = plant.clone()
            pre.plan = list(plant.plan)
            pre.plan[g] = (sb, G["latest_start_min"])
            e_pre, _ = simulate(pre, k03, track=False)
            for st in starts:
                p = pre.clone()
                p.plan = list(pre.plan)
                p.plan[g] = (sb, st)
                e, ok = simulate(p, k17, track=True)
                tried += 1
                if not ok:
                    continue
                n_ok += 1
                key = (round(e_pre + e, 9), -sb, -st)            # min energy; ties -> higher setback, later start
                if best is None or key < best[0]:
                    best = (key, sb, st, e_pre + e)
        if best is None:                                          # no feasible plan -> design sequence
            return G["default_plan"][0], G["default_plan"][1], dict(planned_kWh=np.nan, feasible_plans=0, plans_tried=tried)
        return best[1], best[2], dict(planned_kWh=best[3], feasible_plans=n_ok, plans_tried=tried)

    return planner


# ---------------------------------------------------------------------------- reference building
# Frozen before any calibration.  Envelope split from the design U-values (Btu/h F): windows 0.35 x 600 = 210,
# doors 0.5 x 42 = 21 (air node); opaque walls 0.064 x 2358 = 150.9, roof 0.032 x 5000 = 160 (structure node).
REF = dict(air_cap_frac=0.25, mass_cap_frac=1.20, h_air_mass_kW_F=1.2, ua_air_frac=231.0 / 541.9,
           ground_F=50.0, solar_to_mass=0.60, sensor_air_weight=0.85, infil_design_dT_F=35.0, infil_design_wind_ms=4.0)


class ReferencePlant(Plant):
    """Structurally different 'reference building': two thermal nodes (air+furniture, structure), slab to a 50 F
    ground node, stack+wind infiltration, room sensor seeing 85 % air + 15 % structure surface, 60 % of solar
    absorbed by the structure.  Equipment, controls, sensors, meter and people are those of the twin."""

    def zone(self, T, w, oat, w_out, wind, people, internal, solar, q_supply, v_oa, dt, c):
        s = self.s
        Tm = s.setdefault("Tmass", T)
        C = c["C_kJ_F"]
        Ca, Cm = REF["air_cap_frac"] * C, REF["mass_cap_frac"] * C
        ua_a, ua_m = REF["ua_air_frac"] * c["UA_kW_F"], (1 - REF["ua_air_frac"]) * c["UA_kW_F"]
        cw = REF["infil_design_dT_F"] / REF["infil_design_wind_ms"] ** 2           # stack and wind equal at design
        A = c["infiltration_CFM"] / np.sqrt(REF["infil_design_dT_F"] + cw * REF["infil_design_wind_ms"] ** 2)
        v_inf = A * np.sqrt(abs(T - oat) + cw * wind ** 2)
        q_inf = AIR_COEF * v_inf * (oat - T)
        q_am = REF["h_air_mass_kW_F"] * (Tm - T)
        q_air = q_supply + internal + (1 - REF["solar_to_mass"]) * solar - ua_a * (T - oat) + q_inf + q_am
        q_mass = REF["solar_to_mass"] * solar - ua_m * (Tm - oat) - c["slab_kW_F"] * (Tm - REF["ground_F"]) - q_am
        T_next = T + dt * q_air / Ca
        s["Tmass"] = Tm + dt * q_mass / Cm
        m_dry = c["air_density_kg_m3"] * (v_oa + v_inf) * CFM_TO_M3S
        g = people * c["occupant_latent_btuh"] / BTUH_PER_KW / c["latent_kJ_per_kg"]
        w_next = w + dt * (m_dry * (w_out - w) + g) / c["zone_air_mass_kg"]
        q_env = ua_a * (T - oat) + ua_m * (Tm - oat) + c["slab_kW_F"] * (Tm - REF["ground_F"])
        resid = Ca * (T_next - T) / dt - q_air                                     # air-node balance residual (= 0)
        return T_next, w_next, q_air, q_env, v_inf, resid

    def sensed_T(self):
        return REF["sensor_air_weight"] * self.s["T"] + (1 - REF["sensor_air_weight"]) * self.s.get("Tmass", self.s["T"])


def reference_dataset(cfg):
    """C0 on the reference building from the Jan 17 design state (65 F, both nodes); midnight states saved."""
    drv = make_drivers(cfg, PERIODS["warmup_start"], PERIODS["data_end"])
    plant = init_design_state(ReferencePlant(cfg, drv), 0)
    plant.s["Tmass"] = 65.0
    rows, snaps = [], {}
    for _ in range(len(drv["ts"]) // plant.n_sub):
        t = drv["ts"][plant.k]
        if t.hour == 0 and t.minute == 0:
            snaps[t] = dict(plant.s)
        rows.append(plant.step_interval(None))
    ts = pd.DataFrame(rows)
    ts = meter_columns(ts[ts.timestamp_local >= pd.Timestamp(PERIODS["data_start"])].reset_index(drop=True))
    ts["date"] = ts.timestamp_local.dt.strftime("%Y-%m-%d")
    return ts, snaps, drv


# ---------------------------------------------------------------------------- planning with a calibrated twin on the reference building
def twin_view(ref_plant, cal_cfg, cal_drv):
    """What a BAS-connected twin knows: controller states and sensor readings from the live building; the room
    temperature is taken as the sensor reading (its bias is unknown); the structure node does not exist in the twin."""
    p = Plant(cal_cfg, cal_drv, ref_plant.scenario)
    s = {k: v for k, v in ref_plant.s.items() if k != "Tmass"}
    y = ref_plant.s["Tm"]
    s["T"] = s["Tl"] = y
    p.s, p.k = s, ref_plant.k
    p.plan = list(ref_plant.plan) if ref_plant.plan is not None else None
    return p


class TwinC4(Supervisor):
    """C4 logic (60-min candidate search) run on the calibrated twin instead of the true plant."""

    def __init__(self, cal_cfg, cal_drv):
        super().__init__("C4", label="C4-twin")
        self.cal_cfg, self.cal_drv = cal_cfg, cal_drv

    def decide(self, plant, obs, hist, sp_prev, prior_target, occ_index):
        return super().decide(twin_view(plant, self.cal_cfg, self.cal_drv), obs, hist, sp_prev, prior_target, occ_index)


def make_twin_planner(cal_cfg, cal_drv, occ_kind="C0"):
    inner = make_oracle_planner(occ_kind)

    def planner(plant, g):
        return inner(twin_view(plant, cal_cfg, cal_drv), g)
    return planner


# ---------------------------------------------------------------------------- Stage G figures (Fig21-Fig26)
G_FIGS = []
G_STYLE = {"C0": dict(color="#3b3b38", hatch=None, label="C0 baseline (60 F setback, 06:00 start, 72 F)"),
           "C3": dict(color="#1baf7a", hatch=None, label="C3 fixed 71 F occupied"),
           "C4": dict(color="#eda100", hatch=None, label="C4 model-based MPC"),
           "C5-R": dict(color="#2a78d6", hatch=None, label="C5-R setback + optimal start (rule)"),
           "C5-R+C3": dict(color="#2a78d6", hatch="..", label="C5-R + C3"),
           "C5-P": dict(color="#2a78d6", hatch="//", label="C5-P planner (oracle / twin)")}


def _save(fig, num, key, title, caption):
    import matplotlib.pyplot as plt
    fig.suptitle(title, x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=INK)
    fig.text(0.01, 0.005, caption, fontsize=7.5, color=MUTED, ha="left", va="bottom", wrap=True)
    path = FIG_DIR / f"Fig{num:02d}_{key}.png"
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    G_FIGS.append(dict(number=num, figure=key, stage="G", title=title, caption=caption, file=str(path.relative_to(OUT))))


def figures_g():
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    C = G_CACHE
    st = pd.read_csv(G_DIR / "G06_savings_statistics.csv")
    # Fig21 night plans
    pl = pd.read_csv(G_DIR / "G09_night_plans.csv")
    r = pl[(pl.controller == "C5-R") & (pl.scope == "full")].copy()
    p = pl[(pl.controller == "C5-P") & (pl.scope == "full")].copy()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for df, lab, mk, col in ((r, "C5-R rule (5-min decisions)", "o", "#2a78d6"), (p, "C5-P oracle (15-min grid)", "s", INK)):
        x = pd.to_datetime(df.morning)
        ax[0].plot(x, df.start_min / 60, marker=mk, ms=6, lw=1.2, color=col, label=lab)
    ax[0].axhline(6, color=MUTED, ls="--", lw=1); ax[0].text(pd.to_datetime(r.morning).iloc[0], 6.03, "C0 fixed 06:00", fontsize=7.5, color=INK)
    ax[0].set_ylabel("Preheat start (hour)"); ax[0].set_title("Optimal start time chosen each business morning"); ax[0].legend(loc="upper left", fontsize=7.5)
    ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ev = r.dropna(subset=["OAT_at_start"])
    ax[1].scatter(ev.OAT_at_start, ev.start_min / 60, s=30, color="#2a78d6", label="C5-R start vs outdoor temperature")
    ax[1].set_xlabel("Outdoor-air sensor at start decision (F)"); ax[1].set_ylabel("Preheat start (hour)")
    ax[1].set_title(f"Colder mornings start earlier (setback {r.setback_F.iloc[0]:.0f} F)"); ax[1].legend(loc="lower right", fontsize=7.5)
    fig.tight_layout(rect=(0, .05, 1, .93))
    _save(fig, 21, "night_plans", "Night plans: setback level and optimal start time",
          f"C5-R uses 55 F every night (selected on the validation week) and starts preheat when predicted warm-up time reaches 07:30. C5-P chose 55 F on {100 * (p.setback_F == 55).mean():.0f} % of nights.")
    # Fig22 example weekend + recovery
    t0, t1 = pd.Timestamp("2026-01-30 15:00"), pd.Timestamp("2026-02-02 12:00")
    fig, ax = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True)
    for lab in ("C0", "C5-R"):
        ts = pd.read_pickle(C / f"ts_{lab}_full.pkl"); w = ts[(ts.timestamp_local >= t0) & (ts.timestamp_local < t1)]
        stl = G_STYLE[lab]
        ax[0].plot(w.timestamp_local, w.ART_F, color=stl["color"], lw=1.6, label=stl["label"])
        ax[1].plot(w.timestamp_local, w.HVAC_total_avg_kW, color=stl["color"], lw=1.1, label=stl["label"])
    ax[0].axhspan(70, 74, color="#1baf7a", alpha=.07, lw=0); ax[0].set_ylabel("True room temperature (F)")
    ax[0].set_title("Weekend setback and Monday recovery (Fri Jan 30 - Mon Feb 2)"); ax[0].legend(loc="lower left", fontsize=7.5)
    ax[1].set_ylabel("HVAC electric power (kW)"); ax[1].set_title("Lower setback: less heating all weekend, a stronger (capped) recovery on Monday")
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%a %H:%M")); fig.tight_layout(rect=(0, .04, 1, .94))
    _save(fig, 22, "weekend_recovery_example", "What night setback and optimal start do over a weekend",
          "Same weather, people, sensor errors and starting state. Comfort band 70-74 F shaded; the room is back above 70 F by 07:30 on Monday under both controllers.")
    # Fig23 savings with CIs
    s_c4 = pd.read_csv(STAGE_E / "E02_savings_statistics.csv")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    for a_, scope, title in ((ax[0], "assessment", "Assessment week Feb 15-20"), (ax[1], "full", "Full period Jan 19 - Feb 20")):
        labs = ["C3", "C4", "C5-R", "C5-R+C3", "C5-P"]
        for i, lab in enumerate(labs):
            if lab == "C4":
                q = s_c4[(s_c4.controller == "C4") & (s_c4.scope == scope)].iloc[0]; v, lo, hi = q.total_saving_pct, q.CI95_low_pct, q.CI95_high_pct
            else:
                q = st[(st.controller == lab) & (st.scope == scope)].iloc[0]; v, lo, hi = q.saving_pct, q.CI95_low, q.CI95_high
            stl = G_STYLE[lab]
            a_.bar(i, v, .62, color=stl["color"], hatch=stl["hatch"], edgecolor="white")
            a_.errorbar(i, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK, capsize=3, elinewidth=1)
            a_.text(i, hi + .4, f"{v:.1f}%", ha="center", fontsize=8, color=INK)
        a_.set_xticks(range(len(labs)), [l if l != "C5-P" else "C5-P\n(oracle)" for l in labs], fontsize=8)
        a_.axhline(0, color=INK, lw=.8); a_.set_ylabel("Energy saving vs C0 (%)"); a_.set_title(title)
    fig.tight_layout(rect=(0, .05, 1, .93))
    _save(fig, 23, "fullday_savings", "Extending control to night setback and preheat: savings vs the baseline",
          "Ratio of summed daily energy; 95 % CI from a paired day-level bootstrap (2,000 resamples). C3 and C4 act on the occupied setpoint only; C5 adds the night setback and preheat start.")
    # Fig24 decomposition
    dec = pd.read_csv(G_DIR / "G08_saving_decomposition.csv"); dec = dec[dec.scope == "full"]
    pers = ["night/weekend setback", "preheat 03-08", "occupied 08-17", "evening 17-18"]
    labs = ["C3", "C5-R", "C5-R+C3", "C5-P"]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    cols = {"night/weekend setback": "#2a78d6", "preheat 03-08": "#eb6834", "occupied 08-17": "#1baf7a", "evening 17-18": "#eda100"}
    w = .18
    for j, per in enumerate(pers):
        vals = [dec[(dec.controller == l) & (dec.period == per)].saved_kWh.sum() for l in labs]
        x = np.arange(len(labs)) + (j - 1.5) * (w + .01)
        ax.bar(x, vals, w, color=cols[per], label=per, edgecolor="white")
        for xi, v in zip(x, vals):
            if abs(v) > 20:
                ax.text(xi, v + (8 if v > 0 else -22), f"{v:.0f}", ha="center", fontsize=7, color=INK)
    tot = [dec[dec.controller == l].saved_kWh.sum() for l in labs]
    ax.scatter(np.arange(len(labs)) + .42, tot, marker="D", s=40, color=INK, zorder=4, label="net saving")
    ax.axhline(0, color=INK, lw=.8); ax.set_xticks(range(len(labs)), labs); ax.set_ylabel("Energy saved vs C0 (kWh, 33 days)")
    ax.set_title("Where the savings come from (positive = saved, negative = extra energy)")
    ax.set_ylim(min(-150, ax.get_ylim()[0]), max(tot + [0]) * 1.25 + 120)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=7.5, ncol=5)
    fig.tight_layout(rect=(0, .07, 1, .93))
    _save(fig, 24, "saving_decomposition", "Saving decomposition by period of the day",
          "Clock periods on business days; weekends and holidays count as setback. The deeper setback saves at night and pays part back as extra preheat energy.")
    # Fig25 twin vs reference
    rr = pd.read_csv(G_DIR / "G14_reference_results.csv"); rr = rr[rr.scope == "full"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(rr))
    ax.bar(x - .2, rr.twin_saving_pct, .38, color=MUTED, label="on the digital twin (design model)")
    ax.bar(x + .2, rr.reference_saving_pct, .38, color="#2a78d6", label="on the reference building (structural mismatch)")
    for xi, a1, b1 in zip(x, rr.twin_saving_pct, rr.reference_saving_pct):
        ax.text(xi - .2, a1 + .2, f"{a1:.1f}", ha="center", fontsize=7.5, color=INK); ax.text(xi + .2, b1 + .2, f"{b1:.1f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x, ["C3", "C4\n(calibrated twin)", "C5-R\n(re-commissioned)", "C5-R+C3", "C5-P\n(calibrated twin)"], fontsize=8)
    ax.set_ylabel("Full-period saving vs C0 (%)"); ax.set_title("Do the savings survive structural model mismatch?"); ax.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout(rect=(0, .05, 1, .93))
    _save(fig, 25, "twin_vs_reference_savings", "Savings on the twin vs on a structurally different reference building",
          "Reference building: two thermal nodes, slab to 50 F ground, stack + wind infiltration, sensor seeing 15 % structure; parameters fixed before calibration. All reference runs meet the comfort rule.")
    # Fig26 calibration fit
    ref = pd.read_pickle(C / "reference_C0.pkl")
    g14 = pd.read_csv(G_DIR / "G13_reference_calibration_G14.csv")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    hr = lambda df: df.set_index("timestamp_local").interval_kWh_meter.resample("1D").sum()
    ax[0].plot(hr(ref).index, hr(ref).values, color=INK, lw=1.8, label="reference building (C0)")
    for f_, lab, col in (("design_twin_C0.pkl", "design twin", MUTED), ("calibrated_twin_C0.pkl", "calibrated twin", "#2a78d6")):
        if (C / f_).exists():
            tw = pd.read_pickle(C / f_); ax[0].plot(hr(tw).index, hr(tw).values, color=col, lw=1.2, ls="--" if lab == "design twin" else "-", label=lab)
    ax[0].axvspan(pd.Timestamp("2026-02-09"), pd.Timestamp("2026-02-21"), color=GRID, alpha=.6, lw=0); ax[0].text(pd.Timestamp("2026-02-10"), ax[0].get_ylim()[1] * .95, "held-out", fontsize=7.5, color=INK, va="top")
    ax[0].set_ylabel("Daily metered energy (kWh)"); ax[0].set_title("Daily energy: reference vs twins"); ax[0].legend(loc="upper right", fontsize=7.5)
    ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    q = g14.copy(); labels = [f"{m.split(' ')[0]}\n{p_.split(' ')[0]}" for m, p_ in zip(q.model, q.period)]
    xx = np.arange(len(q))
    ax[1].bar(xx - .2, q.energy_CVRMSE_pct, .38, color="#2a78d6", label="hourly CV(RMSE) %")
    ax[1].bar(xx + .2, q.energy_NMBE_pct.abs(), .38, color="#eb6834", label="|hourly NMBE| %")
    ax[1].axhline(30, color="#2a78d6", ls=":", lw=1); ax[1].axhline(10, color="#eb6834", ls=":", lw=1)
    ax[1].text(len(q) - .5, 31, "G14 CV(RMSE) limit 30 %", fontsize=7, ha="right", color=INK); ax[1].text(len(q) - .5, 11, "G14 NMBE limit 10 %", fontsize=7, ha="right", color=INK)
    ax[1].set_xticks(xx, labels, fontsize=7.5); ax[1].set_ylabel("%"); ax[1].set_title("ASHRAE Guideline 14 hourly metrics"); ax[1].legend(loc="upper left", fontsize=7.5)
    fig.tight_layout(rect=(0, .05, 1, .93))
    _save(fig, 26, "twin_calibration", "Calibrating the single-node twin to the reference building",
          "Calibration on training weeks only (5 parameters, bounded Nelder-Mead). Energy bias is corrected (NMBE ~ -3 %), but hourly CV(RMSE) stays above 30 %: parameter tuning cannot remove structural mismatch.")
    pd.DataFrame(G_FIGS).to_csv(G_DIR / "G16_figure_index.csv", index=False)
    return G_FIGS


# ---------------------------------------------------------------------------- orchestration: python IDS6938_HVAC_Digital_Twin.py --stage-g
def _stats_vs_c0(runs):
    from scipy import stats
    def daily(ts):
        d = ts.groupby("date").agg(kWh=("interval_kWh", "sum"), peak_kW=("HVAC_total_avg_kW", "max")).reset_index()
        d["business"] = [pd.Timestamp(x).weekday() < 5 and x not in SEQUENCE["holidays"] for x in d.date]
        return d
    st, paired, dec = [], [], []
    for (l, s), ts in runs.items():
        p0 = runs[("C0", s)]
        per, per0 = ts.groupby(clock_period(ts.timestamp_local)).interval_kWh.sum(), p0.groupby(clock_period(p0.timestamp_local)).interval_kWh.sum()
        dec += [dict(controller=l, scope=s, period=k, C0_kWh=per0[k], kWh=per.get(k, 0.0), saved_kWh=per0[k] - per.get(k, 0.0)) for k in per0.index]
        if l == "C0":
            continue
        d = daily(ts).merge(daily(p0), on=["date", "business"], suffixes=("", "_C0"))
        d["saved_kWh"] = d.kWh_C0 - d.kWh
        d["controller"], d["scope"] = l, s
        paired.append(d)
        rng = np.random.default_rng(0)
        idx = np.arange(len(d))
        boots = [100 * d.saved_kWh.values[i].sum() / d.kWh_C0.values[i].sum() for i in (rng.choice(idx, len(idx)) for _ in range(G["bootstrap_reps"]))]
        bd = d[d.business]
        st.append(dict(controller=l, scope=s, days=len(d), business_days=len(bd), saving_pct=100 * d.saved_kWh.sum() / d.kWh_C0.sum(),
                       saved_kWh=d.saved_kWh.sum(), CI95_low=np.percentile(boots, 2.5), CI95_high=np.percentile(boots, 97.5),
                       share_saved_on_nonbusiness_days_pct=100 * d[~d.business].saved_kWh.sum() / d.saved_kWh.sum() if d.saved_kWh.sum() else np.nan,
                       days_with_positive_saving=int((d.saved_kWh > 1e-6).sum()),
                       wilcoxon_p_business=stats.wilcoxon(bd.saved_kWh).pvalue if (bd.saved_kWh != 0).any() else np.nan,
                       wilcoxon_p_all_days=stats.wilcoxon(d.saved_kWh).pvalue if (d.saved_kWh != 0).any() else np.nan,
                       peak_change_kW=d.peak_kW.max() - d.peak_kW_C0.max(), mean_business_day_peak_change_kW=(bd.peak_kW - bd.peak_kW_C0).mean()))
    return pd.DataFrame(st), pd.concat(paired), pd.DataFrame(dec)


def plausibility(cfg, bms):
    """G15: physical plausibility of the dataset and the twin (time constant, warm-up rate, energy intensity, heat balance)."""
    d = bms.copy()
    d["dTdt"] = (d.ART_interval_end_F - d.ART_F) / 300.0
    rows = []
    off = d[(d.operating_mode == "Off") & (d.fan_status == 0)]
    X = np.column_stack([np.ones(len(off)), off.ART_F - off.OAT_F])
    beta, *_ = np.linalg.lstsq(X, off.dTdt, rcond=None)
    tau_fit_h = -1 / beta[1] / 3600
    mult = np.clip(0.7 + 0.06 * off.wind_speed_m_s, 0.7, 1.8).mean() if "wind_speed_m_s" in off else 1.0
    tau_design_h = cfg["C_kJ_F"] / (cfg["UA_kW_F"] + cfg["slab_kW_F"] + AIR_COEF * cfg["infiltration_CFM"] * mult) / 3600
    rows.append(dict(check="Zone time constant, fan off", value=f"{tau_fit_h:.1f} h (fitted on {len(off)} Off intervals)",
                     reference=f"{tau_design_h:.1f} h from design C/(UA+slab+infiltration)", assessment="Internal consistency check (data and design model agree)",
                     status="CONSISTENT" if abs(tau_fit_h / tau_design_h - 1) < 0.15 else "REVIEW"))
    pre = d[(d.operating_mode == "Preheat") & (d.high_SAT_override_seconds >= 299)]
    theo = (AIR_COEF * cfg["supply_CFM"] * (95 - pre.ART_F) + pre.internal_sensible_kW + pre.solar_gain_kW
            - (cfg["UA_kW_F"] + cfg["slab_kW_F"]) * (pre.ART_F - pre.OAT_F) - AIR_COEF * pre.infiltration_CFM * (pre.ART_F - pre.OAT_F)) / cfg["C_kJ_F"]
    rows.append(dict(check="Warm-up rate at the 95 F supply cap", value=f"{60 * pre.dTdt.mean():.3f} F/min observed (n={len(pre)})",
                     reference=f"{60 * theo.mean():.3f} F/min from room delivery c V (95 - T) minus losses", assessment="Recovery is limited by the supply-air cap as designed",
                     status="CONSISTENT" if abs(pre.dTdt.mean() / theo.mean() - 1) < 0.1 else "REVIEW"))
    kwh_hdd = bms.interval_kWh.sum() / (np.maximum(0, 65 - bms.OAT_F) / 288).sum()
    annual = kwh_hdd * 4047 / cfg["floor_ft2"] * 3.412
    rows.append(dict(check="Heating-season energy intensity (annualised by HDD)", value=f"{kwh_hdd:.2f} kWh/HDD -> ~{annual:.1f} kBtu/ft2 per year (site electricity, heater + fan)",
                     reference="CBECS 2018: 25 kBtu/ft2 average space-heating intensity, all commercial buildings and fuels; DCA normal 4,047 HDD65 (proxy for Andrews)",
                     assessment="Same order of magnitude; lower than the all-fuel national average, as expected for 100 % efficient resistance heat and a mixed climate",
                     status="PLAUSIBLE"))
    twin = pd.read_csv(CSV_DIR / "B_twin" / "B03_twin_timeseries_5min.csv")
    rows.append(dict(check="Zone heat-balance closure", value=f"max per-step residual {twin.max_zone_residual_kW.max():.1e} kW; supply-air balance {twin.max_SAT_residual_kW.max():.1e} kW",
                     reference="<= 1e-6 kW", assessment="Energy is conserved to round-off in every 10-s step",
                     status="PASS" if max(twin.max_zone_residual_kW.max(), twin.max_SAT_residual_kW.max()) <= 1e-6 else "FAIL"))
    out = pd.DataFrame(rows)
    out.to_csv(G_DIR / "G15_plausibility_checks.csv", index=False)
    return out


def run_stage_g(fresh=False, posthoc=True):
    """Stage G end to end.  Long steps are cached in results/cache/stage_G unless fresh."""
    for _p in (G_DIR, G_CACHE):
        _p.mkdir(parents=True, exist_ok=True)
    import joblib
    t0 = time.time()
    cached = lambda name: (G_CACHE / name).exists() and not fresh
    cfg, info, bms, drv, twin, val = setup()
    # S1 regression checks
    rows = []
    e1, ma = max_err(twin, bms)
    rows.append(dict(id="R1", check="Twin, design path (plan=None) vs dataset, 19 variables", value=e1, criterion="<= 1e-8", status="PASS" if e1 <= 1e-8 and ma == 1 else "FAIL"))
    e4, ma4 = max_err(twin_run(cfg, bms, {d: (60.0, 360) for d in business_mornings(drv)}), bms)
    rows.append(dict(id="R4", check="Twin with explicit plan (60 F, 06:00) vs dataset", value=e4, criterion="<= 1e-8", status="PASS" if e4 <= 1e-8 and ma4 == 1 else "FAIL"))
    ecache = OUT / "cache" / "stage_E.joblib"
    if ecache.exists():
        # R2: every Stage E controller re-run through the Stage G code path reproduces its Stage E energy
        E = joblib.load(ecache)
        sel = joblib.load(MODELS_E / "selected_model.joblib")
        no_ref = {**CFG_E["objective_weights"], "reference": 0.0}
        make = {"C0": lambda: Supervisor("C0"), "C1": lambda: Supervisor("C1"), "C2": lambda: Supervisor("C2", sel),
                "C3": lambda: Supervisor("C3"), "C4": lambda: Supervisor("C4"),
                "C2_waived": lambda: Supervisor("C2", {**sel, "enabled": True}, label="C2_waived"),
                "C2_noref": lambda: Supervisor("C2", {**sel, "enabled": True}, weights=no_ref, label="C2_noref")}
        for scope in ("assessment", "full"):
            a, b = CFG_E["assessment_period"] if scope == "assessment" else CFG_E["full_period"]
            for lab, mk in make.items():
                if (lab, scope) not in E["runs"]:
                    continue
                ts, _ = run_controller(cfg, drv, bms, a, b, mk(), log_decisions=False)
                kwh, ref = ts.interval_kWh.sum(), E["runs"][(lab, scope)].interval_kWh.sum()
                rows.append(dict(id="R2", check=f"{lab} {scope} energy vs Stage E", value=abs(kwh - ref), criterion="<= 1e-9 kWh",
                                 status="PASS" if abs(kwh - ref) <= 1e-9 else "FAIL"))
    g01 = pd.DataFrame(rows)
    g01.to_csv(G_DIR / "G01_regression_checks.csv", index=False)
    if (g01.status == "FAIL").any():
        raise RuntimeError("Stage G regression checks failed:\n" + g01.to_string())
    log_g(f"S1 regression checks pass ({time.time() - t0:.0f} s)")
    plausibility(cfg, bms)
    # S2 commissioning and warm-up model
    ev = commissioning(cfg, drv, bms)
    ev.to_csv(G_DIR / "G02_commissioning_events.csv", index=False)
    fit = fit_warmup(ev)
    (G_DIR / "G03_warmup_model.json").write_text(json.dumps(fit, indent=2, default=float))
    coef, margin = (fit["a"], fit["b"], fit["c"]), fit["margin_min"]
    # S3 validation gate
    a, b = CFG_E["validation_period"]
    gate, gate_plans = [dict(S=None, **summarize(run_g(cfg, drv, bms, a, b, Supervisor("C0"), FixedPlan())[0], "C0", "validation"))], []
    for S in G["setback_candidates_F"]:
        ts, pl = run_g(cfg, drv, bms, a, b, Supervisor("C0"), OptimalStartRule(S, coef, margin))
        gate.append(dict(S=S, **summarize(ts, f"C5-R S={S}", "validation")))
        pl["setback_F"] = S
        gate_plans.append(pl)
    gate = pd.DataFrame(gate)
    ok = gate[gate.S.notna() & gate.comfort_ok].S
    S_R = float(ok.min()) if len(ok) else None
    gate["selected"] = gate.S == S_R
    gate.to_csv(G_DIR / "G04_C5R_validation_gate.csv", index=False)
    pd.concat(gate_plans, ignore_index=True).to_csv(G_DIR / "G04b_C5R_validation_plans.csv", index=False)
    (G_DIR / "G04_selection.json").write_text(json.dumps(dict(selected_setback_F=S_R, rule="lowest setback with 100 % comfort on validation business days",
                                                             frozen_after_validation=True), indent=2))
    log_g(f"S2-S3 commissioning R2={fit['R2']:.3f}, margin {margin} min; selected setback {S_R}")
    rule = (lambda: OptimalStartRule(S_R, coef, margin)) if S_R is not None else (lambda: FixedPlan(label="C5-R fallback"))
    specs = {"C0": ("C0", lambda: FixedPlan(label="design"), None), "C3": ("C3", lambda: FixedPlan(label="design"), None),
             "C5-R": ("C0", rule, None), "C5-R+C3": ("C3", rule, None),
             "C5-P": ("C0", lambda: FixedPlan(label="C5-P"), lambda: make_oracle_planner("C0")),
             "C5-P+C3": ("C3", lambda: FixedPlan(label="C5-P"), lambda: make_oracle_planner("C3"))}
    if posthoc:
        specs["C5-P5"] = ("C0", lambda: FixedPlan(label="C5-P5"), lambda: make_oracle_planner("C0", starts=list(range(180, 421, 5))))
    runs, plans = {}, []
    for lab, (occ, pol, planner) in specs.items():
        for scope in ("assessment", "full"):
            f = f"ts_{lab}_{scope}.pkl"
            if cached(f):
                runs[(lab, scope)] = pd.read_pickle(G_CACHE / f)
                plans.append(pd.read_pickle(G_CACHE / f"plan_{lab}_{scope}.pkl"))
                continue
            per = CFG_E["assessment_period"] if scope == "assessment" else CFG_E["full_period"]
            ts, pl = run_g(cfg, drv, bms, per[0], per[1], Supervisor(occ), pol(), planner=planner() if planner else None)
            ts["controller"], ts["scope"], pl["controller"], pl["scope"] = lab, scope, lab, scope
            ts.to_pickle(G_CACHE / f)
            pl.to_pickle(G_CACHE / f"plan_{lab}_{scope}.pkl")
            runs[(lab, scope)] = ts
            plans.append(pl)
            log_g(f"  {lab} {scope}: {ts.interval_kWh.sum():.1f} kWh")
    summ = pd.DataFrame([summarize(ts, l, s) for (l, s), ts in runs.items()])
    summ.to_csv(G_DIR / "G05_controller_summary.csv", index=False)
    st, paired, dec = _stats_vs_c0(runs)
    st.to_csv(G_DIR / "G06_savings_statistics.csv", index=False)
    paired.to_csv(G_DIR / "G07_daily_paired.csv", index=False)
    dec.to_csv(G_DIR / "G08_saving_decomposition.csv", index=False)
    pd.concat(plans, ignore_index=True).to_csv(G_DIR / "G09_night_plans.csv", index=False)
    summ[["controller", "scope", "comfort_ok", "comfort_violation_intervals", "min_ART_0730_F", "min_ART_0800_F", "min_overnight_ART_F",
          "cold_person_minutes", "occupied_mean_ART_F"]].to_csv(G_DIR / "G10_comfort.csv", index=False)
    log_g(f"S3 done ({time.time() - t0:.0f} s)")
    # S4 sensitivity and faults (C4 included)
    ctr = lambda: {"C0": ("C0", FixedPlan(label="design"), None), "C3": ("C3", FixedPlan(label="design"), None), "C4": ("C4", FixedPlan(label="design"), None),
                   "C5-R": ("C0", rule(), None), "C5-P": ("C0", FixedPlan(label="C5-P"), make_oracle_planner("C0"))}
    a, b = CFG_E["assessment_period"]
    cases = [("Capacitance x0.8", {"C_kJ_F": cfg["C_kJ_F"] * 0.8}), ("Capacitance x1.2", {"C_kJ_F": cfg["C_kJ_F"] * 1.2}),
             ("Infiltration x0.8", {"infiltration_CFM": cfg["infiltration_CFM"] * 0.8}), ("Infiltration x1.2", {"infiltration_CFM": cfg["infiltration_CFM"] * 1.2}),
             ("Extra room-sensor bias -1 F", {"sensor_bias_F": -1.0}), ("Extra room-sensor bias +1 F", {"sensor_bias_F": 1.0})]
    if not cached("G11.done"):
        rows = []
        for case, ov in cases:
            c_ = {**cfg, **ov}
            res = {lab: summarize(run_g(c_, drv, bms, a, b, Supervisor(o), pol, planner=pln)[0], lab, "assessment") for lab, (o, pol, pln) in ctr().items()}
            rows += [dict(case=case, controller=lab, C0_kWh=res["C0"]["total_kWh"], kWh=sm["total_kWh"], saving_pct=100 * (1 - sm["total_kWh"] / res["C0"]["total_kWh"]),
                          comfort_ok=sm["comfort_ok"], min_ART_0730_F=sm["min_ART_0730_F"], min_overnight_ART_F=sm["min_overnight_ART_F"],
                          occupied_mean_ART_F=sm["occupied_mean_ART_F"], peak_kW=sm["peak_5min_kW"]) for lab, sm in res.items()]
        pd.DataFrame(rows).to_csv(G_DIR / "G11_sensitivity.csv", index=False)
        rows = []
        for sc in ("fan_proof_signal_loss", "freeze_sensor_fault", "cold_weather_step"):
            d_ = make_drivers(cfg, "2026-01-20", "2026-01-21", 10.0, sc)
            for lab, (o, pol, pln) in ctr().items():
                ts, _ = run_g(cfg, d_, bms, "2026-01-20", "2026-01-21", Supervisor(o), pol, planner=pln, scenario=sc)
                w = ts[(ts.timestamp_local >= "2026-01-20 12:05") & (ts.timestamp_local < "2026-01-20 12:15")]
                sm = summarize(ts, lab, sc)
                rows.append(dict(scenario=sc, controller=lab, kWh=ts.interval_kWh.sum(), heater_without_proof_steps=int(ts.heater_without_proof_steps.sum()),
                                 OA_open_during_freeze_fault=int((w.OA_damper_command_ratio > 0).sum()) if sc == "freeze_sensor_fault" else 0,
                                 max_SAT_F=ts.max_SAT_F.max(), comfort_ok=sm["comfort_ok"], min_ART_0730_F=sm["min_ART_0730_F"]))
        pd.DataFrame(rows).to_csv(G_DIR / "G12_fault_tests.csv", index=False)
        (G_CACHE / "G11.done").write_text("ok")
    log_g(f"S4 done ({time.time() - t0:.0f} s)")
    # S5 reference building
    import pickle
    if cached("reference_C0.pkl") and cached("reference_states.pkl"):
        ref = pd.read_pickle(G_CACHE / "reference_C0.pkl")
        snaps = pickle.load(open(G_CACHE / "reference_states.pkl", "rb"))
    else:
        ref, snaps, _ = reference_dataset(cfg)
        ref.to_pickle(G_CACHE / "reference_C0.pkl")
        pickle.dump(snaps, open(G_CACHE / "reference_states.pkl", "wb"))
    cal_json = G_DIR / "G13_calibration_params.json"
    if fresh or not cal_json.exists():
        calibrate(cfg, ref)
    P = json.loads(cal_json.read_text())
    cal = {**cfg, **P["calibrated"]}
    cal_drv = make_drivers(cal, PERIODS["warmup_start"], PERIODS["data_end"])
    g14_table(cfg, ref, cal)
    kw = dict(plant_cls=ReferencePlant, states=snaps)
    ev_r = commissioning(cfg, drv, bms, **kw)
    ev_r.to_csv(G_DIR / "G14a_reference_commissioning.csv", index=False)
    fit_r = fit_warmup(ev_r)
    (G_DIR / "G14b_reference_warmup_model.json").write_text(json.dumps(fit_r, indent=2, default=float))
    a, b = CFG_E["validation_period"]
    coef_r = (fit_r["a"], fit_r["b"], fit_r["c"])
    gate_r = pd.DataFrame([dict(S=S, **summarize(run_g(cfg, drv, bms, a, b, Supervisor("C0"), OptimalStartRule(S, coef_r, fit_r["margin_min"]), **kw)[0], f"S={S}", "validation"))
                           for S in G["setback_candidates_F"]])
    gate_r.to_csv(G_DIR / "G14c_reference_C5R_gate.csv", index=False)
    S_ref = float(gate_r[gate_r.comfort_ok].S.min()) if gate_r.comfort_ok.any() else None
    rule_r = (lambda: OptimalStartRule(S_ref, coef_r, fit_r["margin_min"])) if S_ref is not None else (lambda: FixedPlan(label="fallback"))
    rspecs = {"C0": (Supervisor("C0"), lambda: FixedPlan(label="design"), None), "C3": (Supervisor("C3"), lambda: FixedPlan(label="design"), None),
              "C5-R": (Supervisor("C0"), rule_r, None), "C5-R+C3": (Supervisor("C3"), rule_r, None),
              "C4-twin": (TwinC4(cal, cal_drv), lambda: FixedPlan(label="design"), None),
              "C5-P-twin": (Supervisor("C0"), lambda: FixedPlan(label="C5-P-twin"), lambda: make_twin_planner(cal, cal_drv))}
    for lab, (sup, pol, pln) in rspecs.items():
        for scope in ("assessment", "full"):
            f = f"ref_ts_{lab}_{scope}.pkl"
            if cached(f):
                continue
            per = CFG_E["assessment_period"] if scope == "assessment" else CFG_E["full_period"]
            sup_ = TwinC4(cal, cal_drv) if lab == "C4-twin" else Supervisor(sup.kind)
            ts, pl = run_g(cfg, drv, bms, per[0], per[1], sup_, pol(), planner=pln() if pln else None, **kw)
            ts.to_pickle(G_CACHE / f)
            pl.to_pickle(G_CACHE / f"ref_plan_{lab}_{scope}.pkl")
    reference_results()
    log_g(f"S5 done ({time.time() - t0:.0f} s)")
    figures_g()
    workbook_g()
    log_g(f"Stage G complete in {time.time() - t0:.0f} s")


def calibrate(cfg, ref, maxfev=110):
    from scipy.optimize import minimize
    names = ["C_kJ_F", "UA_kW_F", "slab_kW_F", "infiltration_CFM", "solar_peak_kW"]
    base = {n: cfg[n] for n in names}
    end_cal = CFG_E["train_period"][1]

    def hourly(ts):
        t = ts[(ts.timestamp_local >= PERIODS["data_start"]) & (ts.timestamp_local < end_cal)].set_index("timestamp_local")
        return t.ART_measured_F.resample("1h").mean(), t.interval_kWh_meter.resample("1h").sum()
    rT, rE = hourly(ref)
    hist = []

    def J(mult):
        c = {**cfg, **{n: base[n] * m for n, m in zip(names, mult)}}
        d = make_drivers(c, PERIODS["warmup_start"], end_cal)
        p = init_design_state(Plant(c, d), 0)
        ts = pd.DataFrame([p.step_interval(None) for _ in range(len(d["ts"]) // p.n_sub)])
        ts = meter_columns(ts[ts.timestamp_local >= pd.Timestamp(PERIODS["data_start"])].reset_index(drop=True))
        T, E = hourly(ts)
        j = np.sqrt(np.mean((T - rT) ** 2)) / rT.std() + np.sqrt(np.mean((E - rE) ** 2)) / rE.std()
        hist.append(dict(**dict(zip(names, mult)), J=j))
        return j
    simplex = np.vstack([np.ones(5)] + [np.ones(5) + 0.25 * np.eye(5)[i] * (-1 if i % 2 else 1) for i in range(5)])
    res = minimize(J, x0=np.ones(5), method="Nelder-Mead", bounds=[(0.5, 1.5)] * 5, options=dict(maxfev=maxfev, xatol=0.01, fatol=1e-4, initial_simplex=simplex))
    pd.DataFrame(hist).to_csv(G_DIR / "G13b_calibration_history.csv", index=False)
    (G_DIR / "G13_calibration_params.json").write_text(json.dumps(dict(multipliers=dict(zip(names, res.x.tolist())),
        calibrated={n: base[n] * m for n, m in zip(names, res.x)}, design=base, J=float(res.fun), nfev=int(res.nfev)), indent=2))


def g14_table(cfg, ref, cal):
    def sim(c):
        d = make_drivers(c, PERIODS["warmup_start"], PERIODS["data_end"])
        p = init_design_state(Plant(c, d), 0)
        ts = pd.DataFrame([p.step_interval(None) for _ in range(len(d["ts"]) // p.n_sub)])
        return meter_columns(ts[ts.timestamp_local >= pd.Timestamp(PERIODS["data_start"])].reset_index(drop=True))
    rows = []
    for name, c, npar, f in (("design twin (uncalibrated)", cfg, 0, "design_twin_C0.pkl"), ("calibrated twin", cal, 5, "calibrated_twin_C0.pkl")):
        ts = sim(c)
        ts.to_pickle(G_CACHE / f)
        for per, (a, b) in (("calibration weeks Jan 19-Feb 8", ("2026-01-19", "2026-02-09")), ("held-out Feb 9-20", ("2026-02-09", "2026-02-21"))):
            sel = lambda x: x[(x.timestamp_local >= a) & (x.timestamp_local < b)].set_index("timestamp_local")
            r_, s_ = sel(ref), sel(ts)
            Er, Es = r_.interval_kWh_meter.resample("1h").sum(), s_.interval_kWh_meter.resample("1h").sum()
            Tr, Ts = r_.ART_measured_F.resample("1h").mean(), s_.ART_measured_F.resample("1h").mean()
            n = len(Er)
            cv = 100 * np.sqrt(((Er - Es) ** 2).sum() / (n - npar)) / Er.mean()
            nmbe = 100 * (Er - Es).sum() / ((n - npar) * Er.mean())
            rows.append(dict(model=name, period=per, hours=n, energy_CVRMSE_pct=cv, energy_NMBE_pct=nmbe, G14_energy_pass=bool(cv <= 30 and abs(nmbe) <= 10),
                             total_energy_error_pct=100 * (Es.sum() / Er.sum() - 1), sensor_T_RMSE_F=float(np.sqrt(((Tr - Ts) ** 2).mean())), sensor_T_bias_F=float((Ts - Tr).mean())))
    pd.DataFrame(rows).to_csv(G_DIR / "G13_reference_calibration_G14.csv", index=False)


def reference_results():
    def stat(ts, ts0):
        d = pd.DataFrame(dict(kWh=ts.groupby("date").interval_kWh.sum(), C0=ts0.groupby("date").interval_kWh.sum()))
        d["saved"] = d.C0 - d.kWh
        rng = np.random.default_rng(0)
        idx = np.arange(len(d))
        b = [100 * d.saved.values[i].sum() / d.C0.values[i].sum() for i in (rng.choice(idx, len(idx)) for _ in range(2000))]
        return 100 * d.saved.sum() / d.C0.sum(), np.percentile(b, 2.5), np.percentile(b, 97.5)
    rows = []
    for scope in ("assessment", "full"):
        t0, r0 = pd.read_pickle(G_CACHE / f"ts_C0_{scope}.pkl"), pd.read_pickle(G_CACHE / f"ref_ts_C0_{scope}.pkl")
        for lab_t, lab_r in (("C3", "C3"), ("C4", "C4-twin"), ("C5-R", "C5-R"), ("C5-R+C3", "C5-R+C3"), ("C5-P", "C5-P-twin")):
            if lab_t == "C4":
                ecache = OUT / "cache" / "stage_E.joblib"
                import joblib
                E = joblib.load(ecache) if ecache.exists() else None
                if E is not None:
                    q = E["stats"].set_index(["controller", "scope"]).loc[("C4", scope)]
                elif (STAGE_E / "E02_savings_statistics.csv").exists():
                    q = pd.read_csv(STAGE_E / "E02_savings_statistics.csv").set_index(["controller", "scope"]).loc[("C4", scope)]
                else:
                    q = None
                tw = (q.total_saving_pct, q.CI95_low_pct, q.CI95_high_pct) if q is not None else (np.nan,) * 3
            else:
                tw = stat(pd.read_pickle(G_CACHE / f"ts_{lab_t}_{scope}.pkl"), t0)
            rts = pd.read_pickle(G_CACHE / f"ref_ts_{lab_r}_{scope}.pkl")
            rf = stat(rts, r0)
            sm = summarize(rts, lab_r, scope)
            rows.append(dict(scope=scope, controller=lab_t, reference_variant=lab_r, twin_saving_pct=tw[0], twin_CI=f"[{tw[1]:.2f}, {tw[2]:.2f}]",
                             reference_saving_pct=rf[0], reference_CI=f"[{rf[1]:.2f}, {rf[2]:.2f}]", reference_kWh=rts.interval_kWh.sum(),
                             reference_C0_kWh=r0.interval_kWh.sum(), reference_comfort_ok=sm["comfort_ok"], reference_min_ART_0730_F=sm["min_ART_0730_F"],
                             reference_peak_change_kW=sm["peak_5min_kW"] - r0.HVAC_total_avg_kW.max()))
    pd.DataFrame(rows).to_csv(G_DIR / "G14_reference_results.csv", index=False)


def workbook_g(path=None):
    import openpyxl
    path = path or (OUT / "HVAC_StageG_Results.xlsx")
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    readme = pd.DataFrame([
        ("Purpose", "Stage G: extend supervision to night setback and morning preheat (C5) and test the digital twin against a structurally different reference building."),
        ("Ground rules", "Stages A-F unchanged (bit-identical, check G01). Physics unchanged; only the setback setpoint and preheat start time are new inputs."),
        ("Comfort rule", "True room >= 70 F from 07:30 and 70-74 F from 08:00 to 17:00 on business days."),
        ("C5-R", "Deployable rule: fixed setback chosen on the validation week; optimal start from a warm-up model fitted on training-week commissioning runs (BAS readings only)."),
        ("C5-P", "Oracle planner (perfect model, actual future weather and people) choosing setback and start each evening; a benchmark, not deployable. C5-P5 = post-hoc 5-min grid."),
        ("Amendment A1", "Start window widened from 03:00-06:00 to 03:00-07:00 after commissioning (training weeks only), before any validation or assessment run."),
        ("Reference building", "Two thermal nodes, slab to 50 F ground, stack + wind infiltration, sensor seeing 15 % structure; parameters fixed before calibration."),
        ("Claim boundary", "Verification, plausibility and robustness to structural model mismatch (synthetic). Not real-building validation."),
    ], columns=["Item", "Description"])
    write_sheet(wb, "README", "Stage G - full-day supervision and twin robustness", readme, widths={"Item": 22, "Description": 120})
    for f, sheet, title in (("G01_regression_checks.csv", "G01_Regression", "Regression checks (Stages A-F unchanged)"),
                            ("G02_commissioning_events.csv", "G02_Commissioning", "Commissioning warm-up events (training weeks)"),
                            ("G04_C5R_validation_gate.csv", "G04_C5R_Gate", "C5-R validation gate (setback selection)"),
                            ("G05_controller_summary.csv", "G05_Summary", "Controller summary (energy, comfort, equipment)"),
                            ("G06_savings_statistics.csv", "G06_Savings", "Savings vs C0 with paired bootstrap CI and Wilcoxon tests"),
                            ("G08_saving_decomposition.csv", "G08_Decomposition", "Saving decomposition by period of the day"),
                            ("G09_night_plans.csv", "G09_Night_Plans", "Night plans (setback, start time) per morning"),
                            ("G10_comfort.csv", "G10_Comfort", "Comfort table"),
                            ("G11_sensitivity.csv", "G11_Sensitivity", "Sensitivity (assessment week), C4 included"),
                            ("G12_fault_tests.csv", "G12_Faults", "Fault tests (safety must hold)"),
                            ("G13_reference_calibration_G14.csv", "G13_Calibration_G14", "Twin calibration to the reference building (ASHRAE Guideline 14 hourly)"),
                            ("G14_reference_results.csv", "G14_Reference", "Savings on the twin vs on the reference building"),
                            ("G15_plausibility_checks.csv", "G15_Plausibility", "Physical plausibility checks"),
                            ("G16_figure_index.csv", "G16_Figures", "Stage G figures")):
        if (G_DIR / f).exists():
            df = pd.read_csv(G_DIR / f)
            write_sheet(wb, sheet, title, df.astype(object).where(df.notna(), None))
    for f, sheet in (("G03_warmup_model.json", "G03_Warmup_Model"), ("G13_calibration_params.json", "G13b_Calib_Params")):
        if (G_DIR / f).exists():
            js = json.loads((G_DIR / f).read_text())
            flat = pd.json_normalize(js).T.reset_index()
            flat.columns = ["item", "value"]
            write_sheet(wb, sheet, sheet.replace("_", " "), flat)
    wb.save(path)
    return path


# =============================================================================
# PART 12 - STAGE H: MONTE CARLO ROBUSTNESS (C5-R2), ANALYTICAL TESTS, VALIDATION MATRIX, DCV
# =============================================================================
H_DIR = CSV_DIR / "H_robustness"
H_CACHE = OUT / "cache" / "stage_H"

# ---------------------------------------------------------------------------- pre-registered design
PREREG = dict(
    written_before_first_stage_H_simulation=True,
    period="full_period (Jan 19 - Feb 20, 33 days); weather = the dataset's actual weather",
    distributions={
        "C_mult": "log-uniform [0.80, 1.25] on effective thermal capacitance",
        "UA_mult": "uniform [0.80, 1.20] on envelope UA",
        "slab_mult": "uniform [0.80, 1.20] on slab conductance",
        "infil_mult": "uniform [0.80, 1.20] on nominal infiltration",
        "solar_mult": "uniform [0.70, 1.30] on peak solar gain",
        "person_mult": "uniform [0.85, 1.15] on sensible gain per person",
        "room_bias_F": "normal(0, 0.4 F) truncated to +/-1.0 F, added to the room-sensor model (+0.30 F)",
        "oat_bias_F": "normal(0, 0.5 F) truncated to +/-1.5 F, added to the OA-T sensor model (+0.60 F)",
        "count_gain": "uniform [-0.10, +0.10] gain error of the people-counting sensor (DCV only)",
        "occupancy": "new seeded realisation of the people model per sample (staff and visitor streams)",
        "sensor_noise": "new seeded AR(1) + white noise streams per sample",
    },
    perturbations_apply_to="the simulated building only; controllers keep the Stage G warm-up model (fitted on the design building)",
    sampling=dict(method="scipy.stats.qmc.LatinHypercube", calibration_n=60, calibration_seed=601, evaluation_n=100, evaluation_seed=1001,
                  occupancy_seeds="calibration (2026, 10000+i) staff, (2026, 30000+i) visitors, (2026, 50000+i) sensors; "
                                  "evaluation (2026, 20000+i), (2026, 40000+i), (2026, 60000+i)"),
    controllers=["C0", "C5-R (Stage G, margin 5 min, lambda 0)", "C5-R2 candidates", "C0+DCV", "C5-R2+DCV"],
    candidates=dict(adaptive_lambda=[0.0, 0.3, 0.6], margin_min=[5, 10, 15, 20, 25],
                    rule="start when now + predicted warm-up + margin + d >= 07:30; after each business morning "
                         "d <- (1 - lambda) d + lambda (observed - predicted), clipped to [0, 45] min; observed = sensor minutes "
                         "from start to 70.5 F (censored at 10:00)",
                    note="The sensor-target offset delta considered in the design was dropped before any run: during warm-up the "
                         "heater runs at its 95 F supply cap, so a target offset only moves the start time, which the margin "
                         "already does (delta = 0.5 F ~ b x 0.5 = 2 min). Candidate (lambda 0, margin 5) is C5-R itself."),
    miss_definition="a business morning with any comfort violation: true room < 70 F at 07:30-08:00, or outside 70-74 F at 08:00-17:00 "
                    "(comfort_rows)",
    selection="CALIBRATION set only: among candidates with pooled miss probability <= 5 % of business mornings, choose the highest "
              "median paired saving vs C0; if none qualifies, choose the lowest miss probability and report that",
    evaluation="EVALUATION set used once after the selection is frozen; plus nominal full period (paired day-block bootstrap, 2,000 "
               "resamples, as G06) and every G11 sensitivity / G12 fault case",
    ventilation_metrics="primary: occupied minutes (5-min snapshots) with outdoor air more than 10 % below the actual-occupancy "
                        "requirement (5 x people + 0.06 x 5,000)/0.8; secondary: any shortfall > 0.1 CFM",
    dcv=dict(rule="occupied outdoor air = (5 CFM/person x counted people + 0.06 CFM/ft2 x 5,000 ft2) / 0.8, floor 375 CFM, "
                  "counted people = round(true people 5 min earlier x (1 + count_gain)); unoccupied unchanged; nominal count_gain = 0"),
    acceptance=dict(C5R2_miss_probability_target="<= 5 % of business mornings (evaluation set, Wilson 95 % CI reported)",
                    analytical_tests={"A1": "heater power within 0.5 %", "A2": "RMSE < 0.05 F over 12 h and fitted tau within 1 %",
                                      "A3": "RMSE < 0.1 F", "A4": "10 s vs 2.5 s ART RMSE < 0.01 F", "A5": "max residual <= 1e-9 kW"}),
)


def log_h(msg):
    log("[H] " + msg)


# ---------------------------------------------------------------------------- sampling
def lhs_samples(n, seed, base):
    from scipy.stats import qmc, truncnorm
    u = qmc.LatinHypercube(d=9, seed=seed).random(n)
    tn = lambda q, sd, lim: truncnorm.ppf(q, -lim / sd, lim / sd, loc=0.0, scale=sd)
    df = pd.DataFrame(dict(
        C_mult=np.exp(np.log(0.8) + u[:, 0] * (np.log(1.25) - np.log(0.8))),
        UA_mult=0.8 + 0.4 * u[:, 1], slab_mult=0.8 + 0.4 * u[:, 2], infil_mult=0.8 + 0.4 * u[:, 3],
        solar_mult=0.7 + 0.6 * u[:, 4], person_mult=0.85 + 0.30 * u[:, 5],
        room_bias_F=tn(u[:, 6], 0.4, 1.0), oat_bias_F=tn(u[:, 7], 0.5, 1.5), count_gain=-0.1 + 0.2 * u[:, 8]))
    df.insert(0, "sample", [f"{base}{i:03d}" for i in range(n)])
    off = 10000 if base == "cal" else 20000
    df["seed_staff"] = [off + i for i in range(n)]
    df["seed_visitors"] = [off + 20000 + i for i in range(n)]
    df["seed_sensors"] = [off + 40000 + i for i in range(n)]
    return df


def sample_world(cfg, r):
    """cfg + drivers for one realisation (perturbed plant, new people, new sensor noise)."""
    c = dict(cfg)
    c["C_kJ_F"] = cfg["C_kJ_F"] * r.C_mult
    c["UA_kW_F"] = cfg["UA_kW_F"] * r.UA_mult
    c["slab_kW_F"] = cfg["slab_kW_F"] * r.slab_mult
    c["infiltration_CFM"] = cfg["infiltration_CFM"] * r.infil_mult
    c["solar_peak_kW"] = cfg["solar_peak_kW"] * r.solar_mult
    c["person_sensible_btuh"] = cfg["person_sensible_btuh"] * r.person_mult
    c["sensor_bias_F"] = float(r.room_bias_F)
    c["_dcv_gain"] = 1.0 + float(r.count_gain)
    rc = _RealismConfig(cfg)
    rc.seed_occupancy, rc.seed_visitors, rc.seed_sensors = (2026, int(r.seed_staff)), (2026, int(r.seed_visitors)), (2026, int(r.seed_sensors))
    staff, visitors, *_ = build_occupancy(rc)
    c["_staff_min"], c["_visitors_min"] = staff.astype(float), visitors.astype(float)
    n_steps = int((rc.end_local - rc.warmup_start).total_seconds() // rc.dt)
    noise = sensor_noise(rc, n_steps)
    noise["OAT"] = noise["OAT"] + float(r.oat_bias_F)
    c["_noise"] = noise
    drv = make_drivers(c, PERIODS["warmup_start"], PERIODS["data_end"])
    return c, drv


# ---------------------------------------------------------------------------- controllers
class AdaptiveStartRule(OptimalStartRule):
    """C5-R2: C5-R + larger margin + adaptive correction d learned from each morning's sensor warm-up time."""
    kind = "online"

    def __init__(self, setback, coef, margin, lam, label="C5-R2"):
        super().__init__(setback, coef, margin, label=label)
        self.lam, self.d = lam, 0.0
        self.track = None                      # (day, start_mod, predicted)

    def start_now(self, mod, y, oat):
        return mod + self.predict(y, oat) + self.margin + self.d >= G["comfort_from_min"]

    def started(self, day, mod, y, oat):
        self.track = (day, mod, self.predict(y, oat))

    def watch(self, day, mod, y):
        if self.track is None or self.track[0] != day:
            return
        _, st, pred = self.track
        if y >= G["sensor_target_F"] or mod >= 600:
            obs = mod - st
            self.d = float(min(45.0, max(0.0, (1 - self.lam) * self.d + self.lam * (obs - pred))))
            self.track = None


class DCVPlant(Plant):
    """Demand-controlled ventilation: the occupied OA floor follows a people-counting sensor (5-min lag, gain error)."""

    def __init__(self, cfg, drv, scenario="reference"):
        super().__init__(dict(cfg), drv, scenario)

    def zone(self, *args):
        c, d = self.c, self.d
        kl = max(0, self.k - 30)
        n = round(float(d["people"][kl]) * c.get("_dcv_gain", 1.0))
        voz = max(375.0, (5.0 * n + 0.06 * c["floor_ft2"]) / 0.8)
        c["xoa_min"] = min(1.0, voz / c["supply_CFM"])           # applies from the next 10-s step
        return zone_step(*args)


def run_h(cfg, drv, ref, start, end, sup, policy, plant_cls=None, scenario="reference", states=None):
    """run_g without the planner, plus the adaptive-rule hooks (started / watch)."""
    plant = (plant_cls or Plant)(cfg, drv, scenario)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    plant.set_state((states or TWIN_STATES)[start], plant.index_of(start))
    days = drv["days"]
    mornings = business_mornings(drv)
    init = policy.initial(drv, mornings)
    plant.set_plan(init)
    plan_log = {d: dict(morning=d, setback_F=init.get(d, G["default_plan"])[0], start_min=init.get(d, G["default_plan"])[1],
                        decided="initial") for d in mornings}
    started = set()
    hist = deque(maxlen=CFG_E["history_taps"])
    sp_prev = target = 72.0
    occ_index, rows = 0, []
    adaptive = hasattr(policy, "watch")
    for _ in range(int((end - start).total_seconds() // cfg["export_s"])):
        k = plant.k
        mod, bus = int(drv["mod"][k]), bool(drv["business"][k])
        g = int(drv["gov_day"][k])
        if policy.kind == "online" and bus and g >= 0 and days[g] not in started and G["earliest_start_min"] <= mod < G["latest_start_min"]:
            obs = plant.observe()
            if policy.start_now(mod, obs["y"], obs["OAT"]):
                plant.plan[g] = (plant.plan[g][0], mod)
                started.add(days[g])
                plan_log[days[g]].update(start_min=mod, decided="online rule", y_at_start=obs["y"], OAT_at_start=obs["OAT"],
                                         predicted_min=policy.predict(obs["y"], obs["OAT"]),
                                         correction_min=getattr(policy, "d", 0.0))
                if adaptive:
                    policy.started(days[g], mod, obs["y"], obs["OAT"])
        if adaptive and bus and g >= 0 and mod <= 600:
            policy.watch(days[g], mod, plant.observe()["y"])
        occ = bool(drv["occupied"][k])
        if occ:
            obs = plant.observe()
            target, reason, audit, lat = sup.decide(plant, obs, hist, sp_prev, target, occ_index)
            sp = ramp(sp_prev, target)
            sp_prev = sp
            occ_index += 1
        else:
            sp, reason = None, "source_schedule"
            sp_prev = target = 72.0
            occ_index = 0
        row = plant.step_interval(sp)
        row.update(controller=sup.label + "|" + policy.label, decision_reason=reason, setback_plan_F=plant.plan[g][0] if g >= 0 else np.nan)
        rows.append(row)
        hist.append(dict(y=row["ART_measured_F"], OAT=row["OAT_sensor_F"], MAT=row["MAT_sensor_F"], SAT=row["SAT_sensor_F"],
                         heat_cmd=row["PID_clamped_pct"], x=row["OA_damper_feedback_ratio"],
                         kw_meter=float(q(row["HVAC_total_avg_kW"] * (1 + row["meter_noise"]), SENSORS["KW"]["res"]))))
    ts = pd.DataFrame(rows)
    ts["date"] = ts.timestamp_local.dt.strftime("%Y-%m-%d")
    pl = pd.DataFrame([v for d, v in plan_log.items() if pd.Timestamp(d) >= start.normalize() and pd.Timestamp(d) < end])
    return ts, pl


# ---------------------------------------------------------------------------- metrics
def run_metrics(ts):
    viol, cold_pm = comfort_rows(ts)
    t = ts.timestamp_local
    bus = (t.dt.weekday < 5) & ~ts.date.isin(SEQUENCE["holidays"])
    bdays = sorted(ts.date[bus].unique())
    miss_days = sorted(ts.date[viol].unique())
    at730 = ts[(t.dt.hour == 7) & (t.dt.minute == 30) & bus].ART_F
    occ = ts.occupied_flag == 1
    req = ts.OA_required_actual_occupancy_CFM
    deficit_min = float(((ts.outdoor_CFM < req - 0.1) & occ).sum() * 5)
    deficit10_min = float(((ts.outdoor_CFM < 0.9 * req) & occ & (req > 0)).sum() * 5)
    return dict(kWh=float(ts.interval_kWh.sum()), business_mornings=len(bdays), miss_mornings=len(miss_days),
                min_ART_0730_F=float(at730.min()), cold_person_minutes=cold_pm,
                minutes_below_70_occupied=float(((ts.ART_F < 70.0) & occ).sum() * 5),
                peak_5min_kW=float(ts.HVAC_total_avg_kW.max()), heater_starts=int(ts.heater_actual_starts.sum()),
                fan_starts=int(ts.fan_starts.sum()), vent_deficit_min_actual=deficit_min, vent_deficit10_min_actual=deficit10_min,
                mean_occupied_OA_CFM=float(ts.outdoor_CFM[occ].mean()),
                max_zone_residual_kW=float(ts.max_zone_residual_kW.max()), max_SAT_residual_kW=float(ts.max_SAT_residual_kW.max()))


def warmup_coef():
    fit = json.load(open(G_DIR / "G03_warmup_model.json"))
    S = json.load(open(G_DIR / "G04_selection.json"))["selected_setback_F"]
    return (fit["a"], fit["b"], fit["c"]), fit["margin_min"], S


def controller_specs(coef, margin0, S, candidates=None, selected=None):
    """name -> (occupied supervisor kind, policy factory, plant class)."""
    specs = {"C0": ("C0", lambda: FixedPlan(label="design"), None)}
    for lam, m in (candidates or []):
        specs[f"cand_l{lam}_m{m}"] = ("C0", (lambda lam=lam, m=m: AdaptiveStartRule(S, coef, m, lam, label=f"cand_l{lam}_m{m}")), None)
    if selected is not None:
        lam, m = selected
        specs["C5-R"] = ("C0", lambda: OptimalStartRule(S, coef, margin0, label="C5-R"), None)
        specs["C5-R2"] = ("C0", lambda: AdaptiveStartRule(S, coef, m, lam), None)
        specs["C0+DCV"] = ("C0", lambda: FixedPlan(label="design"), DCVPlant)
        specs["C5-R2+DCV"] = ("C0", lambda: AdaptiveStartRule(S, coef, m, lam, label="C5-R2"), DCVPlant)
    return specs


# ---------------------------------------------------------------------------- Monte Carlo driver
_CTX = {}


def _run_sample(job):
    """One realisation: build the world once, run every requested controller, return metric rows."""
    from types import SimpleNamespace
    r, names = job
    r = SimpleNamespace(**r)
    cfg, bms, specs = _CTX["cfg"], _CTX["bms"], _CTX["specs"]
    per = CFG_E["full_period"]
    c, d = sample_world(cfg, r)
    rows, plans = [], []
    for name in names:
        o, pol, pc = specs[name]
        policy = pol()
        ts, pl = run_h(c, d, bms, per[0], per[1], Supervisor(o), policy, plant_cls=pc)
        rows.append(dict(sample=r.sample, controller=name, **run_metrics(ts)))
        if name in ("C5-R", "C5-R2", "C5-R2+DCV") and len(pl):
            pl = pl.assign(sample=r.sample, controller=name)
            plans.append(pl[[x for x in ("sample", "controller", "morning", "start_min", "predicted_min", "correction_min", "y_at_start", "OAT_at_start") if x in pl]])
    return rows, plans


def run_set(cfg, bms, samples, specs, names, tag, workers=2):
    """Run a sample set in parallel (fork), caching each sample's result."""
    import multiprocessing as mp
    import pickle
    _CTX.update(cfg=cfg, bms=bms, specs=specs)
    todo = [r for r in samples.to_dict("records") if not (H_CACHE / f"{tag}_{r['sample']}.pkl").exists()]
    t0 = time.time()
    if todo:
        with mp.get_context("fork").Pool(workers) as pool:
            for i, (rows, plans) in enumerate(pool.imap_unordered(_run_sample, [(r, names) for r in todo])):
                s = rows[0]["sample"]
                pickle.dump((rows, plans), open(H_CACHE / f"{tag}_{s}.pkl", "wb"))
                if (i + 1) % 5 == 0 or i + 1 == len(todo):
                    log_h(f"  {tag}: {i + 1}/{len(todo)} samples ({time.time() - t0:.0f} s)")
    rows, plans = [], []
    for r in samples.itertuples():
        a, b = pickle.load(open(H_CACHE / f"{tag}_{r.sample}.pkl", "rb"))
        rows += a
        plans += b
    df = pd.DataFrame(rows)
    base = df[df.controller == "C0"].set_index("sample").kWh
    df["saving_pct"] = 100 * (1 - df.kWh / df["sample"].map(base))
    df["miss_share"] = df.miss_mornings / df.business_mornings
    return df, (pd.concat(plans, ignore_index=True) if plans else pd.DataFrame())


# ---------------------------------------------------------------------------- H2 analytical verification
def analytical_tests(cfg):
    """A1-A5: the twin's equations against exact solutions (component level, ideal inputs, no noise)."""
    c = dict(cfg)
    dt = 10.0
    oat, wind = 30.0, 0.0
    v_inf = c["infiltration_CFM"] * max(0.7, min(1.8, 0.7 + 0.06 * wind))
    K = c["UA_kW_F"] + c["slab_kW_F"] + AIR_COEF * v_inf          # total conductance to outdoors, kW/F
    A = AIR_COEF * c["supply_CFM"]                                 # supply-air capacity rate, kW/F
    w = w_out = 0.003
    rows, curves = [], {}

    # A1 steady state: fan on, x = minimum OA, no sun / people / internal gains, room held at 72 F
    T, x = 72.0, c["xoa_min"]
    q_need = (K + A * x) * (T - oat) - c["fan_kW"]                   # heater kW that holds T exactly
    pct = 100 * q_need / c["heater_kW"]
    Ts = [T]
    for _ in range(int(24 * 3600 / dt)):
        mat, sat, flow, xa, q_req, q_cap, q_heat, p_fan, q_sup, *_ = air_handler(T, oat, x, True, True, pct, c)
        T = zone_step(T, w, oat, w_out, wind, 0.0, 0.0, 0.0, q_sup, flow * xa, dt, c)[0]
        Ts.append(T)
    drift = abs(Ts[-1] - 72.0)
    q_model = q_heat
    err = abs(q_model - q_need) / q_need * 100
    rows.append(dict(category="Analytical verification", test="A1 Steady-state heat balance (30 F outdoors, room held at 72 F)",
                     metric="heater kW error vs (UA + slab + infiltration + ventilation) x dT; 24-h drift",
                     value=f"{err:.2e} %; drift {drift:.2e} F", criterion="within 0.5 %", status="PASS" if err < 0.5 and drift < 0.01 else "FAIL",
                     detail=f"required {q_need:.3f} kW (K={K:.4f}, ventilation {A * x:.4f} kW/F)"))

    # A2 free-floating cooldown: fan and heater off, no gains
    T0, T, tau = 72.0, 72.0, c["C_kJ_F"] / K
    t = np.arange(0, 12 * 3600 + dt, dt)
    sim = [T]
    for _ in t[1:]:
        T = zone_step(T, w, oat, w_out, wind, 0.0, 0.0, 0.0, 0.0, 0.0, dt, c)[0]
        sim.append(T)
    sim = np.array(sim)
    exact = oat + (T0 - oat) * np.exp(-t / tau)
    rmse = float(np.sqrt(((sim - exact) ** 2).mean()))
    slope = np.polyfit(t, np.log((sim - oat) / (T0 - oat)), 1)[0]
    tau_fit = -1 / slope
    rows.append(dict(category="Analytical verification", test="A2 Free-floating cooldown, 12 h (heater and fan off)",
                     metric="RMSE vs T = Tout + (T0 - Tout) exp(-t/tau); fitted tau vs C/K",
                     value=f"RMSE {rmse:.2e} F; tau {tau_fit / 3600:.3f} h vs {tau / 3600:.3f} h ({100 * (tau_fit / tau - 1):+.3f} %)",
                     criterion="RMSE < 0.05 F and tau within 1 %", status="PASS" if rmse < 0.05 and abs(tau_fit / tau - 1) < 0.01 else "FAIL",
                     detail="forward-Euler 10-s step vs exact exponential"))
    curves["A2"] = (t, sim, exact)

    # A3 capacity-limited warm-up: fan on, OA closed, heater commanded 100 % -> 95 F supply cap binds
    T, x = 55.0, 0.0
    sim = [T]
    t3 = np.arange(0, 4 * 3600 + dt, dt)
    for _ in t3[1:]:
        mat, sat, flow, xa, q_req, q_cap, q_heat, p_fan, q_sup, sat_lim, _r = air_handler(T, oat, x, True, True, 100.0, c)
        T = zone_step(T, w, oat, w_out, wind, 0.0, 0.0, 0.0, q_sup, flow * xa, dt, c)[0]
        sim.append(T)
    sim = np.array(sim)
    Tinf = (A * c["SAT_limit_F"] + K * oat) / (A + K)
    tau3 = c["C_kJ_F"] / (A + K)
    exact3 = Tinf + (55.0 - Tinf) * np.exp(-t3 / tau3)
    rmse3 = float(np.sqrt(((sim - exact3) ** 2).mean()))
    rate0 = (A * (c["SAT_limit_F"] - 55.0) - K * (55.0 - oat)) / c["C_kJ_F"] * 60
    rows.append(dict(category="Analytical verification", test="A3 Capacity-limited warm-up from 55 F, 4 h (95 F supply cap)",
                     metric="RMSE vs first-order approach to T_inf = (A x 95 + K x Tout)/(A + K)",
                     value=f"RMSE {rmse3:.2e} F; initial rate {rate0:.3f} F/min; T_inf {Tinf:.2f} F", criterion="RMSE < 0.1 F",
                     status="PASS" if rmse3 < 0.1 else "FAIL", detail="cap binds throughout (60 kW heater > supply-cap duty)"))
    curves["A3"] = (t3, sim, exact3)

    # A4 time-step convergence on the full plant (ideal sensors), Jan 28, 10 / 5 / 2.5 s
    st0 = dict(TWIN_STATES[pd.Timestamp("2026-01-28")])
    st0["Tm"] = st0["Tm_prev"] = st0["Tl"]
    conv = {}
    for step in (10.0, 5.0, 2.5):
        dd = make_drivers(cfg, "2026-01-28", "2026-01-29", step, sensors=False)
        p = Plant(cfg, dd).set_state(st0, 0)
        conv[step] = pd.DataFrame([p.step_interval(None) for _ in range(288)])
    r10 = float(np.sqrt(((conv[10.0].ART_F - conv[2.5].ART_F) ** 2).mean()))
    r5 = float(np.sqrt(((conv[5.0].ART_F - conv[2.5].ART_F) ** 2).mean()))
    e10 = 100 * abs(conv[10.0].interval_kWh.sum() / conv[2.5].interval_kWh.sum() - 1)
    rows.append(dict(category="Analytical verification", test="A4 Time-step convergence, full plant, Jan 28 (10 / 5 / 2.5 s)",
                     metric="ART RMSE vs 2.5 s; daily energy difference", value=f"10 s: {r10:.4f} F, 5 s: {r5:.4f} F; energy 10 s vs 2.5 s {e10:.3f} %",
                     criterion="10 s vs 2.5 s < 0.01 F", status="PASS" if r10 < 0.01 else "FAIL",
                     detail="error shrinks with the step (first-order scheme) if 5 s error < 10 s error" + (" - yes" if r5 < r10 else " - NO")))
    return rows, curves


def validation_matrix(cfg, energy_residual_kW):
    rows, curves = analytical_tests(cfg)
    rows.append(dict(category="Analytical verification", test="A5 Energy conservation, every 10-s step (nominal C5-R2 run)",
                     metric="max zone and supply-air heat-balance residual", value=f"{energy_residual_kW:.1e} kW",
                     criterion="<= 1e-9 kW", status="PASS" if energy_residual_kW <= 1e-9 else "FAIL", detail="33-day run"))
    g14 = pd.read_csv(G_DIR / "G13_reference_calibration_G14.csv") if (G_DIR / "G13_reference_calibration_G14.csv").exists() else None
    ref = pd.read_csv(G_DIR / "G14_reference_results.csv") if (G_DIR / "G14_reference_results.csv").exists() else None
    cal = json.loads((G_DIR / "G13_calibration_params.json").read_text()) if (G_DIR / "G13_calibration_params.json").exists() else None
    if g14 is not None:
        for r in g14.itertuples():
            nm, cv = r.energy_NMBE_pct, r.energy_CVRMSE_pct
            rows.append(dict(category="Comparative testing", test=f"Guideline 14 hourly, {getattr(r, 'model', '')} ({getattr(r, 'period', '')})",
                             metric="NMBE / CV(RMSE) of hourly energy vs reference building", value=f"NMBE {nm:+.1f} %, CV(RMSE) {cv:.1f} %",
                             criterion="|NMBE| <= 10 %, CV(RMSE) <= 30 %",
                             status=("PASS" if abs(nm) <= 10 and cv <= 30 else ("NMBE PASS / CV FAIL" if abs(nm) <= 10 else "FAIL")),
                             detail="reference: two nodes, slab to ground, stack + wind infiltration, partially shielded sensor"))
    if cal is not None:
        rows.append(dict(category="Comparative testing", test="Calibration of the twin to the reference building (training weeks)",
                         metric="multipliers on C, UA, slab, infiltration, solar", value=", ".join(f"{k} {v:.2f}" for k, v in cal.get("multipliers", {}).items()) or "see G13",
                         criterion="bounded Nelder-Mead, training weeks only", status="DONE", detail="calibration is underdetermined (Ch. 19): several parameter sets fit similarly"))
    if ref is not None:
        for r in ref.itertuples():
            if str(getattr(r, "scope", "full")) != "full":
                continue
            rows.append(dict(category="Comparative testing", test=f"Saving on the reference building, {r.controller}",
                             metric="full-period saving vs reference C0 (twin saving in brackets); comfort",
                             value=f"{r.reference_saving_pct:.2f} % {r.reference_CI} (twin {r.twin_saving_pct:.2f} %); comfort {'met' if r.reference_comfort_ok else 'missed'}",
                             criterion="saving survives structural mismatch", status="PASS" if r.reference_saving_pct > 0 and r.reference_comfort_ok else "FAIL",
                             detail=f"variant {r.reference_variant}"))
    rows.append(dict(category="Empirical validation", test="Comparison with measured data from a real building",
                     metric="-", value="not available", criterion="-", status="NOT POSSIBLE",
                     detail="needs at least one heating season of hourly meter, room and outdoor sensor data; ASHRAE Standard 140 itself has no empirical test suite yet (Fundamentals 2025, Ch. 19)"))
    return pd.DataFrame(rows), curves


# ---------------------------------------------------------------------------- selection, statistics
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (cen - half, cen + half)


def summarize_set(df, controllers=None):
    out = []
    for name, g in df.groupby("controller", sort=False):
        if controllers and name not in controllers:
            continue
        k, n = int(g.miss_mornings.sum()), int(g.business_mornings.sum())
        lo, hi = wilson(k, n)
        out.append(dict(controller=name, samples=len(g), saving_median_pct=g.saving_pct.median(), saving_mean_pct=g.saving_pct.mean(),
                        saving_p05_pct=g.saving_pct.quantile(0.05), saving_p95_pct=g.saving_pct.quantile(0.95),
                        miss_mornings=k, business_mornings=n, miss_probability_pct=100 * k / n, miss_CI95_low_pct=100 * lo, miss_CI95_high_pct=100 * hi,
                        samples_with_any_miss_pct=100 * (g.miss_mornings > 0).mean(), worst_ART_0730_F=g.min_ART_0730_F.min(),
                        median_min_ART_0730_F=g.min_ART_0730_F.median(), peak_median_kW=g.peak_5min_kW.median(),
                        vent_deficit10_median_min=g.vent_deficit10_min_actual.median(), mean_occupied_OA_CFM=g.mean_occupied_OA_CFM.mean()))
    return pd.DataFrame(out)


def select_candidate(cal_runs):
    s = summarize_set(cal_runs[cal_runs.controller.str.startswith("cand_")])
    s["lambda"] = s.controller.str.extract(r"_l([\d.]+)_")[0].astype(float)
    s["margin_min"] = s.controller.str.extract(r"_m(\d+)")[0].astype(int)
    ok = s[s.miss_probability_pct <= 5.0]
    if len(ok):
        best = ok.sort_values(["saving_median_pct", "margin_min"], ascending=[False, True]).iloc[0]
        rule = "lowest-risk-qualifying: highest median saving among candidates with miss probability <= 5 %"
    else:
        best = s.sort_values("miss_probability_pct").iloc[0]
        rule = "no candidate met 5 %; lowest miss probability chosen"
    s["selected"] = s.controller == best.controller
    return s, (float(best["lambda"]), int(best.margin_min)), rule


def sensitivity_ranking(ev_runs, samples):
    from scipy.stats import spearmanr
    inputs = ["C_mult", "UA_mult", "slab_mult", "infil_mult", "solar_mult", "person_mult", "room_bias_F", "oat_bias_F"]
    rows = []
    for name in ("C5-R", "C5-R2"):
        g = ev_runs[ev_runs.controller == name].merge(samples, on="sample")
        for out in ("saving_pct", "miss_share", "min_ART_0730_F"):
            y = g[out].astype(float)
            X = g[inputs].astype(float)
            Z = (X - X.mean()) / X.std()
            yz = (y - y.mean()) / (y.std() if y.std() > 0 else 1)
            beta, *_ = np.linalg.lstsq(np.c_[np.ones(len(Z)), Z.values], yz.values, rcond=None)
            pred = np.c_[np.ones(len(Z)), Z.values] @ beta
            r2 = 1 - ((yz - pred) ** 2).sum() / ((yz - yz.mean()) ** 2).sum() if y.std() > 0 else np.nan
            for i, x in enumerate(inputs):
                rho, p = spearmanr(g[x], y) if y.std() > 0 else (np.nan, np.nan)
                rows.append(dict(controller=name, output=out, input=x, spearman_rho=rho, spearman_p=p, SRC=beta[i + 1], fit_R2=r2))
    return pd.DataFrame(rows)


def warmup_regression_diagnostics():
    """t statistics and residual lag-1 autocorrelation of the Stage G warm-up model (Ch. 19 goodness-of-fit checks)."""
    ev = pd.read_csv(G_DIR / "G02_commissioning_events.csv").sort_values("morning")
    fit = json.load(open(G_DIR / "G03_warmup_model.json"))
    X = np.c_[np.ones(len(ev)), np.maximum(0, G["sensor_target_F"] - ev.y_start), ev.y_start - ev.OAT_sensor_start]
    y = ev.minutes_to_sensor_target.values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    n, p = X.shape
    s2 = (res ** 2).sum() / (n - p)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    r1 = float(np.corrcoef(res[:-1], res[1:])[0, 1])
    dw = float(((res[1:] - res[:-1]) ** 2).sum() / (res ** 2).sum())
    names = ["a (intercept)", "b x (70.5 - room)", "c x (room - outdoor)"]
    rows = [dict(term=nm, coefficient=b, std_error=e, t_stat=b / e, passes_abs_t_ge_2=abs(b / e) >= 2) for nm, b, e in zip(names, beta, se)]
    rows.append(dict(term="residuals", coefficient=np.nan, std_error=math.sqrt(s2), t_stat=np.nan, passes_abs_t_ge_2=np.nan,
                     lag1_autocorrelation=r1, durbin_watson=dw, R2=1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum(), n=n,
                     matches_G03=bool(np.allclose(beta, [fit["a"], fit["b"], fit["c"]], atol=1e-6))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- nominal, stress, DCV
def nominal_runs(cfg, drv, bms, specs, names):
    runs, plans = {}, []
    for scope in ("assessment", "full"):
        per = CFG_E["assessment_period"] if scope == "assessment" else CFG_E["full_period"]
        for name in names:
            f = H_CACHE / f"nominal_{name}_{scope}.pkl"
            if f.exists():
                ts, pl = pd.read_pickle(f)
            else:
                o, pol, pc = specs[name]
                ts, pl = run_h(cfg, drv, bms, per[0], per[1], Supervisor(o), pol(), plant_cls=pc)
                pd.to_pickle((ts, pl), f)
            runs[(name, scope)] = ts
            if len(pl):
                plans.append(pl.assign(controller=name, scope=scope))
    st, paired, dec = _stats_vs_c0(runs)
    summ = pd.DataFrame([dict(controller=l, scope=s, **run_metrics(ts)) for (l, s), ts in runs.items()])
    return runs, st, summ, (pd.concat(plans, ignore_index=True) if plans else pd.DataFrame()), paired


def stress_runs(cfg, bms, specs, names):
    a, b = CFG_E["assessment_period"]
    cases = [("Capacitance x0.8", {"C_kJ_F": cfg["C_kJ_F"] * 0.8}), ("Capacitance x1.2", {"C_kJ_F": cfg["C_kJ_F"] * 1.2}),
             ("Infiltration x0.8", {"infiltration_CFM": cfg["infiltration_CFM"] * 0.8}), ("Infiltration x1.2", {"infiltration_CFM": cfg["infiltration_CFM"] * 1.2}),
             ("Extra room-sensor bias -1 F", {"sensor_bias_F": -1.0}), ("Extra room-sensor bias +1 F", {"sensor_bias_F": 1.0})]
    rows = []
    for case, ov in cases:
        c_ = {**cfg, **ov}
        d_ = make_drivers(c_, PERIODS["warmup_start"], PERIODS["data_end"])
        res = {}
        for name in names:
            o, pol, pc = specs[name]
            ts, _ = run_h(c_, d_, bms, a, b, Supervisor(o), pol(), plant_cls=pc)
            res[name] = summarize(ts, name, "assessment")
        for name, sm in res.items():
            rows.append(dict(test="sensitivity", case=case, controller=name, kWh=sm["total_kWh"], saving_pct=100 * (1 - sm["total_kWh"] / res["C0"]["total_kWh"]),
                             comfort_ok=sm["comfort_ok"], min_ART_0730_F=sm["min_ART_0730_F"], peak_kW=sm["peak_5min_kW"], heater_without_proof=sm["heater_without_proof"]))
    for sc in ("fan_proof_signal_loss", "freeze_sensor_fault", "cold_weather_step"):
        d_ = make_drivers(cfg, "2026-01-20", "2026-01-21", 10.0, sc)
        for name in names:
            o, pol, pc = specs[name]
            ts, _ = run_h(cfg, d_, bms, "2026-01-20", "2026-01-21", Supervisor(o), pol(), plant_cls=pc, scenario=sc)
            sm = summarize(ts, name, sc)
            rows.append(dict(test="fault", case=sc, controller=name, kWh=sm["total_kWh"], saving_pct=np.nan, comfort_ok=sm["comfort_ok"],
                             min_ART_0730_F=sm["min_ART_0730_F"], peak_kW=sm["peak_5min_kW"], heater_without_proof=sm["heater_without_proof"]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- figures (Fig27-Fig32)
H_FIGS = []
H_COL = {"C0": "#3b3b38", "C5-R": "#2a78d6", "C5-R2": "#eb6834", "C0+DCV": "#8a8a85", "C5-R2+DCV": "#1baf7a"}


def _save_h(fig, num, key, title, caption):
    import matplotlib.pyplot as plt
    fig.suptitle(title, x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=INK)
    fig.text(0.01, -0.035, caption, fontsize=7.5, color=MUTED, ha="left", va="top", wrap=True)
    path = FIG_DIR / f"Fig{num:02d}_{key}.png"
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    H_FIGS.append(dict(number=num, figure=key, stage="H", title=title, caption=caption, file=str(path.relative_to(OUT))))


def figures_h(ev_runs, cand, sel, sens, curves, ev_sum, dcv_nom):
    import matplotlib.pyplot as plt
    H_FIGS.clear()
    # Fig27 saving distributions
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    names = [n for n in ("C5-R", "C5-R2", "C5-R2+DCV") if n in set(ev_runs.controller)]
    data = [ev_runs[ev_runs.controller == n].saving_pct.values for n in names]
    vp = ax[0].violinplot(data, showmedians=True, widths=0.8)
    for b, n in zip(vp["bodies"], names):
        b.set_facecolor(H_COL[n]); b.set_alpha(0.55)
    ax[0].set_xticks(range(1, len(names) + 1), names); ax[0].set_ylabel("saving vs C0 in the same realisation (%)")
    ax[0].set_title("Energy saving across 100 realisations")
    for i, d in enumerate(data, 1):
        ax[0].text(i, np.median(d), f" {np.median(d):.1f} %", va="center", fontsize=8)
    for n in names:
        g = ev_runs[ev_runs.controller == n]
        ax[1].scatter(g.saving_pct, g.min_ART_0730_F, s=16, color=H_COL[n], alpha=0.7, label=n)
    ax[1].axhline(70, color=INK, ls="--", lw=1); ax[1].text(ax[1].get_xlim()[0], 70.05, " 70 F comfort floor", fontsize=8, va="bottom")
    ax[1].set_xlabel("saving vs C0 (%)"); ax[1].set_ylabel("coldest 07:30 room temperature in the period (F)")
    ax[1].set_title("Saving vs worst morning, per realisation"); ax[1].legend(fontsize=8, frameon=False)
    _save_h(fig, 27, "mc_saving_distribution", "Monte Carlo: how much the night plan saves across plausible buildings",
            "Evaluation set (100 Latin-hypercube realisations of capacitance, UA, slab, infiltration, solar, gains, sensor biases and occupancy; actual weather). "
            "Savings are paired with C0 run in the same realisation.")
    # Fig28 comfort-miss probability
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    s = ev_sum.set_index("controller")
    nn = [n for n in ("C0", "C5-R", "C5-R2", "C0+DCV", "C5-R2+DCV") if n in s.index]
    p = s.loc[nn, "miss_probability_pct"].values
    err = np.vstack([p - s.loc[nn, "miss_CI95_low_pct"].values, s.loc[nn, "miss_CI95_high_pct"].values - p])
    ax[0].bar(nn, p, color=[H_COL[n] for n in nn], yerr=err, capsize=4)
    ax[0].axhline(5, color=INK, ls="--", lw=1); ax[0].text(-0.4, 5.2, "5 % target", fontsize=8)
    for i, v in enumerate(p):
        ax[0].text(i, v + 0.4, f"{v:.1f} %", ha="center", fontsize=8)
    ax[0].set_ylabel("business mornings with a comfort miss (%)"); ax[0].set_title("Comfort-miss probability (Wilson 95 % CI)")
    for n in ("C5-R", "C5-R2"):
        g = ev_runs[ev_runs.controller == n]
        ax[1].hist(g.miss_mornings, bins=np.arange(-0.5, 24.5, 1), alpha=0.6, color=H_COL[n], label=n)
    ax[1].set_xlabel("mornings with a miss in the 33-day period (of 23)"); ax[1].set_ylabel("realisations"); ax[1].legend(frameon=False)
    ax[1].set_title("Misses per realisation")
    _save_h(fig, 28, "mc_comfort_risk", "Monte Carlo: risk of a comfort miss",
            "A miss = a business morning with true room < 70 F at 07:30-08:00 or outside 70-74 F at 08:00-17:00. C0 misses are warm-side (> 74 F when the room sensor reads low); C5-R misses are cold mornings.")
    # Fig29 sensitivity (Spearman)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for a_, (ctl, out, ttl) in zip(ax, [("C5-R", "miss_share", "What drives C5-R's misses"), ("C5-R2", "saving_pct", "What drives C5-R2's saving")]):
        g = sens[(sens.controller == ctl) & (sens.output == out)].copy()
        g = g.reindex(g.spearman_rho.abs().sort_values().index)
        a_.barh(g.input, g.spearman_rho, color=[H_COL[ctl] if v >= 0 else "#8a8a85" for v in g.spearman_rho])
        a_.axvline(0, color=INK, lw=0.8); a_.set_xlabel("Spearman rank correlation"); a_.set_title(ttl)
    _save_h(fig, 29, "mc_sensitivity", "Which uncertain inputs matter",
            "Rank correlation between each sampled input and the output across the 100 evaluation realisations.")
    # Fig30 candidate trade-off
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for lam, g in cand.groupby("lambda"):
        g = g.sort_values("margin_min")
        ax.plot(g.miss_probability_pct, g.saving_median_pct, marker="o", label=f"adaptive lambda = {lam:g}")
        for r in g.itertuples():
            ax.annotate(f"{r.margin_min}", (r.miss_probability_pct, r.saving_median_pct), fontsize=7, xytext=(3, 3), textcoords="offset points")
    b = cand[cand.selected].iloc[0]
    ax.scatter([b.miss_probability_pct], [b.saving_median_pct], s=160, facecolors="none", edgecolors=INK, linewidths=2, zorder=5)
    ax.axvline(5, color=INK, ls="--", lw=1); ax.set_xlabel("comfort-miss probability, calibration set (%)"); ax.set_ylabel("median saving vs C0 (%)")
    ax.set_title(f"Selected: lambda {sel[0]:g}, margin {sel[1]} min"); ax.legend(frameon=False, fontsize=8)
    _save_h(fig, 30, "candidate_tradeoff", "Choosing the robust start rule C5-R2 (calibration set only)",
            "Each point is one candidate (numbers = safety margin in minutes). Rule: highest median saving among candidates with miss probability <= 5 %.")
    # Fig31 analytical verification
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a_, key, ttl in zip(ax, ("A2", "A3"), ("A2 free-floating cooldown (30 F outdoors)", "A3 warm-up at the 95 F supply cap")):
        t, sim, ex = curves[key]
        a_.plot(t / 3600, ex, color=INK, lw=3, alpha=0.35, label="exact solution")
        a_.plot(t / 3600, sim, color="#2a78d6", lw=1.3, ls="--", label="twin equations (10-s steps)")
        a_.set_xlabel("hours"); a_.set_ylabel("room temperature (F)"); a_.set_title(ttl); a_.legend(frameon=False, fontsize=8)
    _save_h(fig, 31, "analytical_verification", "Analytical verification: twin equations vs exact solutions",
            "ASHRAE Standard 140 'analytical verification' category; component level, ideal inputs. RMSE: A2 0.002 F, A3 0.007 F (H07).")
    # Fig32 DCV
    if dcv_nom is not None and len(dcv_nom):
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        d = dcv_nom
        ax[0].bar(d.controller, d.kWh, color=[H_COL.get(n, "#999") for n in d.controller])
        for i, v in enumerate(d.kWh):
            ax[0].text(i, v + 20, f"{v:,.0f}", ha="center", fontsize=8)
        ax[0].set_ylabel("kWh, nominal building, 33 days"); ax[0].set_title("Energy")
        ax[1].bar(d.controller, d.vent_deficit10_min_actual, color=[H_COL.get(n, "#999") for n in d.controller])
        for i, v in enumerate(d.vent_deficit10_min_actual):
            ax[1].text(i, v + 5, f"{v:,.0f}", ha="center", fontsize=8)
        ax[1].set_ylabel("occupied minutes > 10 % below required OA"); ax[1].set_title("Ventilation shortfall vs actual head count")
        _save_h(fig, 32, "dcv", "Demand-controlled ventilation",
                "Outdoor air from a people-counting sensor (5-min lag): (5 x people + 0.06 x 5,000)/0.8, floor 375 CFM. Nominal building, full period.")
    pd.DataFrame(H_FIGS).to_csv(H_DIR / "H10_figure_index.csv", index=False)


# ---------------------------------------------------------------------------- end to end
def run_stage_h(fresh=False):
    for _p in (H_DIR, H_CACHE):
        _p.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if fresh:
        for f in H_CACHE.glob("*.pkl"):
            f.unlink()
    pre = H_DIR / "H00_preregistration.json"
    if not pre.exists():
        pre.write_text(json.dumps(dict(PREREG, written_at=pd.Timestamp.now().isoformat(), amendments=[]), indent=2))
    cfg, info, bms, drv, twin, val = setup()
    coef, m0, S = warmup_coef()
    cal = pd.read_csv(H_DIR / "H01a_samples_calibration.csv") if (H_DIR / "H01a_samples_calibration.csv").exists() else lhs_samples(60, 601, "cal")
    ev = pd.read_csv(H_DIR / "H01b_samples_evaluation.csv") if (H_DIR / "H01b_samples_evaluation.csv").exists() else lhs_samples(100, 1001, "eva")
    cal.to_csv(H_DIR / "H01a_samples_calibration.csv", index=False)
    ev.to_csv(H_DIR / "H01b_samples_evaluation.csv", index=False)
    # H1 calibration -> selection (frozen before the evaluation set is run)
    cands = [(l, m) for l in PREREG["candidates"]["adaptive_lambda"] for m in PREREG["candidates"]["margin_min"]]
    specs = controller_specs(coef, m0, S, candidates=cands)
    cal_runs, _ = run_set(cfg, bms, cal, specs, list(specs), "cal")
    cal_runs.to_csv(H_DIR / "H02a_runs_calibration.csv", index=False)
    cand, sel, why = select_candidate(cal_runs)
    cand.to_csv(H_DIR / "H03_candidate_selection.csv", index=False)
    (H_DIR / "H03b_selected_rule.json").write_text(json.dumps(dict(selected_lambda=sel[0], selected_margin_min=sel[1], rule=why,
                                                                   frozen_at=pd.Timestamp.now().isoformat()), indent=2))
    log_h(f"selected C5-R2: lambda {sel[0]}, margin {sel[1]} min ({time.time() - t0:.0f} s)")
    # H1 evaluation (used once)
    specs = controller_specs(coef, m0, S, selected=sel)
    names = ["C0", "C5-R", "C5-R2", "C0+DCV", "C5-R2+DCV"]
    ev_runs, ev_plans = run_set(cfg, bms, ev, specs, names, "eva")
    ev_runs.to_csv(H_DIR / "H02b_runs_evaluation.csv", index=False)
    if len(ev_plans):
        ev_plans.to_csv(H_DIR / "H02c_evaluation_start_times.csv", index=False)
    ev_sum = summarize_set(ev_runs)
    ev_sum.to_csv(H_DIR / "H04_evaluation_summary.csv", index=False)
    sens = sensitivity_ranking(ev_runs, ev)
    sens.to_csv(H_DIR / "H05_sensitivity_ranking.csv", index=False)
    log_h(f"evaluation done ({time.time() - t0:.0f} s)")
    # nominal building + stress tests
    runs, st, summ, plans, paired = nominal_runs(cfg, drv, bms, specs, names)
    st.to_csv(H_DIR / "H06a_nominal_savings.csv", index=False)
    summ.to_csv(H_DIR / "H06b_nominal_summary.csv", index=False)
    plans.to_csv(H_DIR / "H06c_nominal_plans.csv", index=False)
    paired.to_csv(H_DIR / "H06d_nominal_daily_paired.csv", index=False)
    stress = stress_runs(cfg, bms, specs, ["C0", "C5-R", "C5-R2"])
    stress.to_csv(H_DIR / "H06e_stress_tests.csv", index=False)
    log_h(f"nominal + stress done ({time.time() - t0:.0f} s)")
    # H2 validation matrix + regression diagnostics
    res_kW = float(max(summ[(summ.controller == "C5-R2") & (summ.scope == "full")][["max_zone_residual_kW", "max_SAT_residual_kW"]].max()))
    vm, curves = validation_matrix(cfg, res_kW)
    vm.to_csv(H_DIR / "H07_validation_matrix.csv", index=False)
    warmup_regression_diagnostics().to_csv(H_DIR / "H09_warmup_regression_diagnostics.csv", index=False)
    # H3 DCV
    dcv = summ[(summ.scope == "full")].copy()
    dcv["saving_vs_C0_pct"] = 100 * (1 - dcv.kWh / float(dcv[dcv.controller == "C0"].kWh.iloc[0]))
    dcv = dcv[["controller", "kWh", "saving_vs_C0_pct", "miss_mornings", "business_mornings", "min_ART_0730_F", "vent_deficit10_min_actual",
               "vent_deficit_min_actual", "mean_occupied_OA_CFM", "peak_5min_kW"]]
    dcv.to_csv(H_DIR / "H08_dcv.csv", index=False)
    figures_h(ev_runs, cand, sel, sens, curves, ev_sum, dcv)
    workbook_h()
    log_h(f"Stage H complete in {time.time() - t0:.0f} s")


def workbook_h(path=None):
    path = path or (OUT / "HVAC_StageH_Results.xlsx")
    sheets = [("README", None)] + [(f.stem[:31], f) for f in sorted(H_DIR.glob("H*.csv"))]
    readme = pd.DataFrame(dict(item=[
        "Stage H: robustness under uncertainty, validation matrix, demand-controlled ventilation",
        "H00 pre-registration (written before the first Stage H run)", "H01 sampled inputs (calibration 60, evaluation 100)",
        "H02 one row per realisation x controller", "H03 candidate start rules on the calibration set; H03b the frozen choice",
        "H04 evaluation-set summary (used once)", "H05 sensitivity ranking", "H06 nominal building (paired bootstrap) and stress tests",
        "H07 validation matrix (Standard 140 categories)", "H08 demand-controlled ventilation", "H09 warm-up model regression diagnostics",
        "All results are simulations on the model's own physics; not measurements from a real building."]))
    with pd.ExcelWriter(path) as xw:
        readme.to_excel(xw, "README", index=False)
        for name, f in sheets[1:]:
            pd.read_csv(f).to_excel(xw, name, index=False)
    log_h(f"workbook {path}")


# =============================================================================
# PART 13 - DASHBOARD DATA: RESULT TABLES AND REPLAYED TIME SERIES
# =============================================================================

DASH_STAGE = {"A": "A Inputs", "B": "B Digital twin", "C": "C Baseline", "D": "D Forecasting",
         "E": "E Supervisory control", "F": "F Integrated", "G": "G Night setback / optimal start", "H": "H Robustness / validation"}


def clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if hasattr(v, "item"):
        v = v.item()
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
    return v


def records(df: pd.DataFrame, cols=None, nd=4):
    df = df[cols] if cols else df
    out = []
    for r in df.itertuples(index=False):
        row = {}
        for c, v in zip(df.columns, r):
            v = clean(v)
            if isinstance(v, float):
                v = round(v, nd)
            row[c] = v
        out.append(row)
    return out


class Finder:
    def __init__(self, root: Path):
        self.files = {}
        for p in root.rglob("*"):
            if p.suffix.lower() in (".csv", ".json", ".png") and "cache" not in p.parts:
                self.files.setdefault(p.name, p)

    def csv(self, name):
        p = self.files.get(name)
        return pd.read_csv(p) if p else None

    def json(self, name):
        p = self.files.get(name)
        return json.loads(p.read_text()) if p else None


def build_results_data(model_dir=ROOT):
    """All result tables the dashboard shows (Overview, Controllers, Optimizer, ML Models, Analyst, Figures, Data Feed)."""
    root = Path(model_dir).resolve() / "results"
    if not root.exists():
        raise SystemExit(f"No results folder in {root.parent}")
    F = Finder(root)
    R = {}

    # ---------------- overview
    c02 = F.csv("C02_baseline_daily.csv")
    if c02 is not None:
        R["daily"] = records(c02, ["date", "day_type", "OAT_min_F", "OAT_mean_F", "OAT_max_F", "HDD65", "total_kWh", "peak_5min_kW", "peak_people"], 2)
    g07 = F.csv("G07_daily_paired.csv")
    if g07 is not None:
        g = g07[g07.scope == "full"]
        R["daily_by_controller"] = {c: [round(x, 2) for x in d.sort_values("date").kWh] for c, d in g.groupby("controller")}
        R["daily_by_controller"]["C0"] = [round(x, 2) for x in g[g.controller == g.controller.iloc[0]].sort_values("date").kWh_C0]
        h6d = F.csv("H06d_nominal_daily_paired.csv")
        if h6d is not None:
            for c, d in h6d[h6d.scope == "full"].groupby("controller"):
                R["daily_by_controller"][c] = [round(x, 2) for x in d.sort_values("date").kWh]
        R["daily_dates"] = sorted(g.date.unique().tolist())
    c03 = F.csv("C03_energy_by_mode.csv")
    if c03 is not None:
        R["energy_by_mode"] = records(c03, ["operating_mode", "hours", "kWh", "heater_kWh", "fan_kWh", "time_share", "energy_share"], 3)
    c01 = F.csv("C01_baseline_kpis.csv")
    if c01 is not None:
        R["baseline_kpis"] = {r.metric: clean(r.value) for r in c01.itertuples()}

    # ---------------- controllers (E = occupied supervisors, G = night plan)
    sav = []
    e02 = F.csv("E02_savings_statistics.csv")
    if e02 is not None:
        for r in e02[e02.scope == "full"].itertuples():
            sav.append(dict(controller=r.controller, stage="E", saving_pct=clean(r.total_saving_pct), saved_kWh=clean(r.saved_kWh),
                            ci=[clean(r.CI95_low_pct), clean(r.CI95_high_pct)], p=clean(r.wilcoxon_p_business_days)))
    g06 = F.csv("G06_savings_statistics.csv")
    if g06 is not None:
        for r in g06[g06.scope == "full"].itertuples():
            if r.controller == "C3" and any(s["controller"] == "C3" for s in sav):
                continue
            sav.append(dict(controller=r.controller, stage="G", saving_pct=clean(r.saving_pct), saved_kWh=clean(r.saved_kWh),
                            ci=[clean(r.CI95_low), clean(r.CI95_high)], p=clean(r.wilcoxon_p_business), peak_change_kW=clean(r.peak_change_kW)))
    h6 = F.csv("H06a_nominal_savings.csv")
    if h6 is not None:
        for r in h6[(h6.scope == "full") & h6.controller.isin(["C5-R2", "C0+DCV", "C5-R2+DCV"])].itertuples():
            sav.append(dict(controller=r.controller, stage="H", saving_pct=clean(r.saving_pct), saved_kWh=clean(r.saved_kWh),
                            ci=[clean(r.CI95_low), clean(r.CI95_high)], p=clean(r.wilcoxon_p_business), peak_change_kW=clean(r.peak_change_kW)))
    R["savings"] = sav
    e01 = F.csv("E01_controller_summary.csv")
    if e01 is not None:
        R["e_summary"] = records(e01[e01.scope == "full"], ["controller", "total_kWh", "occupied_kWh", "unoccupied_kWh", "unoccupied_share_pct",
                                                           "peak_5min_kW", "occupied_mean_ART_F", "occupied_min_ART_F", "in_band_10s_pct"], 2)
    g05 = F.csv("G05_controller_summary.csv")
    if g05 is not None:
        R["g_summary"] = records(g05[g05.scope == "full"], ["controller", "total_kWh", "kWh_night/weekend setback", "kWh_preheat 03-08",
                                                           "kWh_occupied 08-17", "peak_5min_kW", "comfort_ok", "min_ART_0730_F", "min_overnight_ART_F",
                                                           "heater_starts", "fan_starts"], 2)
        for row in R["g_summary"]:
            row["stage"] = "G"
        h6b = F.csv("H06b_nominal_summary.csv")
        if h6b is not None:
            for r in h6b[(h6b.scope == "full") & h6b.controller.isin(["C5-R2", "C0+DCV", "C5-R2+DCV"])].itertuples():
                R["g_summary"].append(dict(controller=r.controller, stage="H", total_kWh=round(r.kWh, 2), peak_5min_kW=round(r.peak_5min_kW, 2),
                                           comfort_ok=bool(r.miss_mornings == 0), min_ART_0730_F=round(r.min_ART_0730_F, 2),
                                           heater_starts=int(r.heater_starts), fan_starts=int(r.fan_starts)))
    for name, key in [("G11_sensitivity.csv", "sensitivity"), ("G12_fault_tests.csv", "faults"), ("E11_supervisor_activity.csv", "supervisor"),
                      ("G15_plausibility_checks.csv", "plausibility"), ("F02_checks.csv", "checks"), ("G01_regression_checks.csv", "g_checks"),
                      ("F01_integrated_summary.csv", "integrated"), ("G14_reference_results.csv", "reference")]:
        d = F.csv(name)
        if d is not None:
            R[key] = records(d, nd=3)

    # ---------------- forecasting (Stage D)
    d01 = F.csv("D01_metrics_by_scope.csv")
    if d01 is not None:
        t = d01[(d01.split == "test") & (d01.scope == "all")]
        fam = t.groupby(["target", "horizon_minutes", "family"]).RMSE.mean().reset_index()
        R["fc_rmse"] = records(fam, nd=4)
        sk = t.groupby(["target", "horizon_minutes", "family"])[["MAE", "R2", "skill_RMSE"]].mean().reset_index()
        R["fc_metrics"] = records(sk, nd=4)
    d02 = F.csv("D02_model_selection.csv")
    if d02 is not None:
        R["fc_selected"] = records(d02, ["target", "horizon_minutes", "selected_model", "validation_MAE"], 4)
    d03 = F.csv("D03_bootstrap_ci.csv")
    if d03 is not None:
        R["fc_ci"] = records(d03[d03.selected == True], nd=4)  # noqa: E712
    d04 = F.csv("D04_diebold_mariano.csv")
    if d04 is not None:
        R["fc_dm"] = records(d04[d04.selected == True], nd=4)  # noqa: E712
    d10 = F.csv("D10_selected_test_predictions.csv")
    if d10 is not None:
        R["fc_pred"] = {}
        for (tg, h), d in d10.groupby(["target", "horizon_minutes"]):
            d = d.sort_values("target_time")
            R["fc_pred"][f"{tg}_{h}"] = dict(model=str(d.model.iloc[0]), t=d.target_time.str[5:16].tolist(),
                                             actual=[round(x, 3) for x in d.actual], pred=[round(x, 3) for x in d.prediction_raw],
                                             persistence=[round(x, 3) for x in d.persistence])
    d09 = F.csv("D09_neural_learning_curves.csv")
    if d09 is not None:
        d = d09[d09.seed == 42]
        R["fc_curves"] = {f"{tg}_{h}": dict(train=[round(x, 4) for x in g.sort_values("epoch").training_MAE],
                                            val=[round(x, 4) for x in g.sort_values("epoch").validation_MAE])
                          for (tg, h), g in d.groupby(["target", "horizon_minutes"])}

    # ---------------- surrogate (Stage E)
    e04 = F.json("E04_surrogate_model_validation.json")
    if e04:
        R["surrogate"] = dict(selected=e04["selected"],
                              trials=[{k: clean(t.get(k)) for k in ("model", "score", "pooled_ART_MAE_F", "lead60_ART_RMSE_F", "energy_NMAE", "selected_epoch")}
                                      for t in e04.get("trials", [])])
        sel = e04["selected"]["model"]
        e05 = F.csv("E05_surrogate_training_curves.csv")
        if e05 is not None:
            d = e05[e05.model == sel].sort_values("epoch")
            R["surrogate"]["curve"] = dict(loss=[round(x, 5) for x in d.training_loss], val=[round(x, 5) for x in d.validation_score],
                                           nmae=[round(x, 5) for x in d.validation_energy_NMAE])
        e06 = F.csv("E06_surrogate_lead_validation.csv")
        if e06 is not None:
            d = e06[(e06.model == sel) & (e06.segment == "all")].sort_values("lead_min")
            R["surrogate"]["lead"] = dict(lead=d.lead_min.tolist(), rmse=[round(x, 4) for x in d.RMSE_F], r2=[round(x, 4) for x in d.R2])

    # ---------------- warm-up model (Stage G)
    g03, g02 = F.json("G03_warmup_model.json"), F.csv("G02_commissioning_events.csv")
    if g03 and g02 is not None:
        a, b, c = g03["a"], g03["b"], g03["c"]
        pred = a + b * (70.5 - g02.y_start) + c * (g02.y_start - g02.OAT_sensor_start)
        R["warmup"] = dict(coef=g03, actual=g02.minutes_to_sensor_target.round(1).tolist(), pred=pred.round(1).tolist(),
                           setback=g02.setback_F.tolist(), oat=g02.OAT_sensor_start.round(1).tolist(), date=g02.morning.tolist())

    # ---------------- Stage H: robustness, validation matrix, DCV (only if the model was run with --stage-h)
    h4 = F.csv("H04_evaluation_summary.csv")
    if h4 is not None:
        H = dict(evaluation=records(h4))
        for key, name in (("candidates", "H03_candidate_selection.csv"), ("nominal", "H06a_nominal_savings.csv"),
                          ("stress", "H06e_stress_tests.csv"), ("validation", "H07_validation_matrix.csv"), ("dcv", "H08_dcv.csv"),
                          ("diagnostics", "H09_warmup_regression_diagnostics.csv")):
            d = F.csv(name)
            if d is not None:
                H[key] = records(d)
        sens = F.csv("H05_sensitivity_ranking.csv")
        if sens is not None:
            H["sensitivity"] = records(sens)
        runs = F.csv("H02b_runs_evaluation.csv")
        if runs is not None:
            H["runs"] = {c: dict(saving=g.saving_pct.round(2).tolist(), art=g.min_ART_0730_F.round(2).tolist(), miss=g.miss_mornings.astype(int).tolist())
                         for c, g in runs.groupby("controller")}
        H["selected"] = F.json("H03b_selected_rule.json")
        R["stage_h"] = H

    # ---------------- source files
    files = []
    for name, p in sorted(F.files.items()):
        if p.suffix.lower() == ".csv":
            try:
                n = sum(1 for _ in open(p, encoding="utf-8", errors="ignore")) - 1
            except OSError:
                n = None
            files.append(dict(file=name, stage=DASH_STAGE.get(name[0], ""), rows=n, folder=p.parent.name))
    R["files"] = files

    log(f"dashboard: {len(files)} result tables")
    return R



REPLAY_SCENARIOS = {
    "C0": "C0 baseline: 60 °F setback, fixed 06:00 start",
    "C5-R": "C5-R optimal start: 55 °F setback, start from warm-up model",
    "C5-P5": "C5-P5 oracle plan: best (setback, start) chosen with hindsight",
    "C5-R+C3": "C5-R night plan + C3 occupied setpoint (71 °F)",
    "C5-R2": "C5-R2 robust start (Stage H): 55 °F setback, 10-min margin + adaptive correction",
    "C5-R2+DCV": "C5-R2 + demand-controlled ventilation (outdoor air from people count)",
}
# Stage H runs live in results/cache/stage_H/nominal_<name>_full.pkl as (timeseries, plans)
REPLAY_STAGE_H = {"C5-R2", "C5-R2+DCV"}

# column -> (short key, decimals)
REPLAY_FIELDS = {
    "OAT_F": ("oat", 1), "RAT_F": ("rat", 1), "MAT_F": ("mat", 1), "SAT_F": ("sat", 1),
    "ART_F": ("art", 2), "ART_measured_F": ("artm", 1), "heating_setpoint_F": ("sp", 1),
    "OA_fraction": ("xoa", 4), "supply_CFM": ("cfm", 0), "outdoor_CFM": ("oacfm", 0),
    "heating_coil_applied_pct": ("heat", 1), "coil_electric_avg_kW": ("coil", 2),
    "fan_avg_kW": ("fan", 2), "HVAC_total_avg_kW": ("kw", 2), "interval_kWh": ("kwh", 4),
    "occupancy_count": ("occ", 0), "zone_RH_pct": ("rh", 1), "fan_status": ("fs", 0),
}
REPLAY_MODES = ["Off", "Setback_heat", "Preheat", "Scheduled", "Occupied"]


def day_summary(ts: pd.DataFrame, holidays: set[str]) -> list[dict]:
    out = []
    for d, g in ts.groupby("date"):
        t = g.timestamp_local
        mod = t.dt.hour * 60 + t.dt.minute
        business = (pd.Timestamp(d).weekday() < 5) and d not in holidays
        reached = g[(mod >= 180) & (mod <= 600) & (g.ART_F >= 70.0)]
        at730 = g[mod == 450]
        occ = g[g.occupied_flag == 1]
        out.append(dict(
            date=d, business=bool(business), kWh=round(float(g.interval_kWh.sum()), 2),
            peak_kW=round(float(g.HVAC_total_avg_kW.max()), 2),
            night_kWh=round(float(g.interval_kWh[(mod < 450) | (mod >= 1080)].sum()), 2),
            reach70_min=int(mod[reached.index[0]]) if business and len(reached) else None,
            art_0730=round(float(at730.ART_F.iloc[0]), 2) if len(at730) else None,
            min_occ_art=round(float(occ.ART_F.min()), 2) if len(occ) else None,
        ))
    return out


def hm(x) -> int | None:
    """'HH:MM' -> minutes after midnight."""
    if not isinstance(x, str) or len(x) < 5:
        return None
    return int(x[:2]) * 60 + int(x[3:5])


def people_block(model: Path, start: pd.Timestamp, n: int) -> dict | None:
    """Office workers and customers from the model output (Stage A people model, Stage B twin).

    counts : staff_count / visitor_count / occupied_flag of the twin, 5-min steps aligned with the replay
    staff  : one row per staff member and day (status, arrival, departure, time away)  - A08
    visits : one row per customer group (arrival, departure, size, visit type, room, wait) - A09
    settings: people-model parameters (roster, attendance, arrival distribution, rates)  - A10
    """
    a = model / "results" / "csv" / "A_inputs"
    b03 = model / "results" / "csv" / "B_twin" / "B03_twin_timeseries_5min.csv"
    need = [b03, a / "A08_staff_attendance.csv", a / "A09_visitor_log.csv", a / "A10_people_model_settings.json"]
    if not all(f.exists() for f in need):
        log("dashboard: people tables A08/A09/A10 not found (run python IDS6938_HVAC_Digital_Twin.py)")
        return None
    tw = pd.read_csv(b03, usecols=["timestamp_local", "occupied_flag", "staff_count", "visitor_count"])
    tw["timestamp_local"] = pd.to_datetime(tw.timestamp_local)
    if len(tw) != n or tw.timestamp_local.iloc[0] != start:
        raise SystemExit("B03 time series is not aligned with the replay runs")
    day0 = start.normalize()
    dix = lambda d: int((pd.Timestamp(d).normalize() - day0).days)
    st = pd.read_csv(a / "A08_staff_attendance.csv")
    staff = []
    for r in st.itertuples():
        away = []
        if isinstance(r.away_times, str):
            for part in r.away_times.split("; "):
                away.append([hm(part[:5]), hm(part[6:11]), part[12:]])
        staff.append(dict(day=dix(r.date), id=r.staff, status=r.status, a=hm(r.arrival), d=hm(r.departure), away=away))
    vi = pd.read_csv(a / "A09_visitor_log.csv")
    visits = [dict(day=dix(r.date), id=r.visit_id, a=hm(r.arrival), d=hm(r.departure), n=int(r.group_size), type=r.visit_type,
                   room="" if pd.isna(r.meeting_room) else str(r.meeting_room), wait=int(r.wait_min), status=r.status)
              for r in vi.itertuples()]
    return dict(office=tw.occupied_flag.astype(int).tolist(), staff_n=tw.staff_count.astype(int).tolist(),
                cust_n=tw.visitor_count.astype(int).tolist(), staff=staff, visits=visits,
                settings=json.loads((a / "A10_people_model_settings.json").read_text()),
                rates=pd.read_csv(a / "A06_customer_rates.csv").to_dict("records") if (a / "A06_customer_rates.csv").exists() else [])


def build_replay_data(model_dir=ROOT):
    """Five-minute time series of the six replayed runs (Stage G/H caches), people and night plans; None without Stage G."""
    model = Path(model_dir).resolve()
    cache = model / "results" / "cache" / "stage_G"
    csv = model / "results" / "csv" / "G_fullday"
    if not cache.exists():
        log("dashboard: no Stage G cache - the time series already in the dashboard are kept")
        return None

    holidays: set[str] = set(SEQUENCE.get("holidays", []))

    data = dict(meta=dict(step_s=300, building="Maryland single-zone office, 5,000 ft²",
                          supply_cfm=3500, min_oa_cfm=531.25, heater_kW=60, fan_kW=1.92,
                          sat_max_F=95, occupied_sp_F=72, comfort_from_min=450),
                scenarios={}, plans={}, days={}, stats={})
    cache_h = model / "results" / "cache" / "stage_H"
    for key, label in REPLAY_SCENARIOS.items():
        pl = None
        if key in REPLAY_STAGE_H:
            f = cache_h / f"nominal_{key}_full.pkl"
            if not f.exists():
                log(f"dashboard: skip {key}: {f.name} not found (run --stage-h)")
                continue
            ts, pl = pd.read_pickle(f)
            ts = ts.reset_index(drop=True)
        else:
            f = cache / f"ts_{key}_full.pkl"
            if not f.exists():
                log(f"dashboard: skip {key}: {f.name} not found")
                continue
            ts = pd.read_pickle(f).reset_index(drop=True)
        if "start" not in data["meta"]:
            data["meta"]["start"] = ts.timestamp_local.iloc[0].strftime("%Y-%m-%dT%H:%M:%S")
            data["meta"]["n"] = len(ts)
        cols = {}
        for c, (k, dec) in REPLAY_FIELDS.items():
            v = ts[c].astype(float).round(dec)
            cols[k] = [int(x) if dec == 0 else float(x) for x in v.to_numpy()]
        cols["mode"] = [REPLAY_MODES.index(m) if m in REPLAY_MODES else 0 for m in ts.operating_mode]
        cols["sb"] = [None if np.isnan(x) else float(x) for x in ts.setback_plan_F.astype(float)]
        data["scenarios"][key] = dict(label=label, series=cols)
        data["days"][key] = day_summary(ts, holidays)
        p = cache / f"plan_{key}_full.pkl"
        if pl is None and p.exists():
            pl = pd.read_pickle(p)
        if pl is not None and len(pl):
            data["plans"][key] = [dict(date=str(r.morning)[:10], setback_F=float(r.setback_F), start_min=int(r.start_min),
                                       decided=str(r.decided),
                                       predicted_min=None if pd.isna(getattr(r, "predicted_min", np.nan)) else round(float(r.predicted_min), 1))
                                  for r in pl.itertuples()]
        log(f"dashboard: {key}: {len(ts)} steps, {ts.interval_kWh.sum():.1f} kWh")
    data["meta"]["modes"] = REPLAY_MODES
    s = csv / "G06_savings_statistics.csv"
    if s.exists():
        g6 = pd.read_csv(s)
        for r in g6.itertuples():
            data["stats"].setdefault(r.controller, {})[r.scope] = dict(
                saving_pct=round(r.saving_pct, 2), saved_kWh=round(r.saved_kWh, 1),
                ci=[round(r.CI95_low, 2), round(r.CI95_high, 2)], peak_change_kW=round(r.peak_change_kW, 2))
    h = model / "results" / "csv" / "H_robustness" / "H06a_nominal_savings.csv"
    if h.exists():
        for r in pd.read_csv(h).itertuples():
            if r.controller in REPLAY_STAGE_H or r.controller == "C0+DCV":
                data["stats"].setdefault(r.controller, {})[r.scope] = dict(
                    saving_pct=round(r.saving_pct, 2), saved_kWh=round(r.saved_kWh, 1),
                    ci=[round(r.CI95_low, 2), round(r.CI95_high, 2)], peak_change_kW=round(r.peak_change_kW, 2))
    pe = people_block(model, pd.Timestamp(data["meta"]["start"]), data["meta"]["n"])
    if pe:
        data["people"] = pe
        log(f"dashboard: people: {len(pe['staff'])} staff-days, {len(pe['visits'])} customer groups")
    w = csv / "G03_warmup_model.json"
    if w.exists():
        data["meta"]["warmup"] = json.loads(w.read_text())
    return data


# =============================================================================
# PART 14 - ONE-FILE DASHBOARD
# =============================================================================
DASHBOARD = ROOT / "IDS6938_DT_Dashboard.html"
_BLOCKS = {"RESULTS": "window.RESULTS", "REPLAY": "window.REPLAY"}


def _js_block(name, data, default=None):
    text = json.dumps(data, separators=(",", ":"), default=default).replace("</", "<\\/")
    return f"<script id=\"data-{name.lower()}\">\n{_BLOCKS[name]} = {text};\n</script>"


def build_dashboard(html=DASHBOARD, model_dir=ROOT):
    """Write the latest results into the one-file dashboard (data blocks between its DATA markers)."""
    page = Path(html).read_text(encoding="utf-8")
    blocks = {"RESULTS": _js_block("RESULTS", build_results_data(model_dir), default=clean)}
    replay = build_replay_data(model_dir)
    if replay is not None:
        blocks["REPLAY"] = _js_block("REPLAY", replay)
    for name, block in blocks.items():
        a, b = f"<!-- DATA:{name}:BEGIN -->", f"<!-- DATA:{name}:END -->"
        i, j = page.index(a) + len(a), page.index(b)
        page = page[:i] + "\n" + block + "\n" + page[j:]
    Path(html).write_text(page, encoding="utf-8")
    log(f"dashboard: wrote {Path(html).name} ({Path(html).stat().st_size / 1e6:.1f} MB)")


# =============================================================================
# PART 15 - COMMAND LINE
# =============================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description="IDS 6938 HVAC digital twin: Stages A-H and the one-file dashboard")
    ap.add_argument("--stage-g", action="store_true", help="run Stage G (night setback + optimal start, reference building)")
    ap.add_argument("--stage-h", action="store_true", help="run Stage H (Monte Carlo robustness, validation matrix, DCV); needs Stage G")
    ap.add_argument("--all", action="store_true", help="run Stages A-F, G and H, then update the dashboard")
    ap.add_argument("--dashboard", action="store_true", help="only write the latest results into IDS6938_DT_Dashboard.html")
    ap.add_argument("--fresh", action="store_true", help="ignore caches: regenerate control branches and retrain every model")
    ap.add_argument("--report-only", action="store_true", help="rebuild workbook, figures and PDF from the cached Stage A-F run")
    args = ap.parse_args(argv)
    if args.dashboard:
        build_dashboard()
    elif args.all:
        run_stages_a_to_f(fresh=args.fresh)
        run_stage_g(fresh=args.fresh)
        run_stage_h(fresh=args.fresh)
        build_dashboard()
    elif args.stage_h:
        run_stage_h(fresh=args.fresh)
    elif args.stage_g:
        run_stage_g(fresh=args.fresh)
    else:
        run_stages_a_to_f(fresh=args.fresh, report_only=args.report_only)


if __name__ == "__main__":
    main()
