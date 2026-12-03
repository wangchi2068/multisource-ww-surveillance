"""
Strict parsers for the four public RKI source files and the causal weekly panel.

Design rules enforced here
--------------------------
1.  **Only raw, causally valid wastewater columns are ever used.**
    ``amelag_aggregierte_kurve.tsv`` ships a ``vorhersage`` column produced by a GAM
    smoother fitted on the *whole* published series, plus ``obere_schranke`` /
    ``untere_schranke`` (pointwise 95% CI of that smoother).  Those columns are
    centred smoothers: at date ``d`` they contain information from dates ``> d``,
    i.e. the future.  They are therefore *never* loaded into any model here: the
    loader keeps ``viruslast`` (raw measured gene copies/L) only.  Downstream
    feature construction (``src.ww_features``) has no access to the smoother at
    all, and ``tests/test_multisource.py`` asserts that the parser exposes no such
    key.
2.  **Exact-date alignment.**  The clinical triangle
    (``et-aci-nowcasting/data/rki_clean_triangles.npz``, key ``de_00plus``) and the
    AMELAG weekly curve are aligned on identical ISO date strings; no reindexing,
    forward/backward filling or interpolation is performed.  Every model is
    responsible for its own causal as-of lookup.
3.  **Truth vs. observable.**  ``de_00plus`` is a reporting triangle of daily
    hospitalisations by reporting delay ``d = 0..21``.  ``de_final_80plus`` is the
    full 80-day sum ("final" truth).  ``cumsum(tri)[:, 21]`` is the quantity that
    is *observable* at a 21-day delay; ``de_final_80plus`` is the truth used only
    for retrospective scoring.
"""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(PROJ_DIR, "data")
DE_ARCHIVE_NPZ = os.path.join(DATA_DIR, "de_multisource_triangles.npz")
US_ARCHIVE_NPZ = os.path.join(DATA_DIR, "us_cdc_multisource.npz")

DELAY_MAX = 21  # clinical reporting-delay horizon of the RKI triangle


# --------------------------------------------------------------------------------------
# hashing / provenance
# --------------------------------------------------------------------------------------
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# ISO week helpers (Germany reports weekly surveillance in ISO weeks)
# --------------------------------------------------------------------------------------
def iso_week(d: _dt.date) -> str:
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


def iso_week_monday(tag: str) -> _dt.date:
    y, w = tag.split("-W")
    return _dt.date.fromisocalendar(int(y), int(w), 1)


def iso_week_wednesday(tag: str) -> _dt.date:
    y, w = tag.split("-W")
    return _dt.date.fromisocalendar(int(y), int(w), 3)


def _read_rows(path: str, delimiter: str) -> List[dict]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def _num(s: str) -> float:
    s = (s or "").strip()
    if s == "" or s.upper() == "NA":
        return float("nan")
    return float(s)


# --------------------------------------------------------------------------------------
# 1. AMELAG wastewater (national aggregated curve)
# --------------------------------------------------------------------------------------
WW_TYPES = ("SARS-CoV-2", "Influenza A", "Influenza B", "Influenza A+B", "RSV A", "RSV B", "RSV A/B", "RSV A+B")


def load_amelag(path: str | None = None) -> Dict[str, Dict[str, np.ndarray]]:
    """Parse ``amelag_aggregierte_kurve.tsv`` -> ``{typ: {dates, viruslast, n, anteil_bev}}``.

    Only ``viruslast`` (raw measured load) is retained.  ``vorhersage`` and the
    smoother bounds are *discarded on purpose* (see module docstring).
    """
    path = path or os.path.join(DATA_DIR, "amelag_aggregierte_kurve.tsv")
    out: Dict[str, List[Tuple[str, float, int, float]]] = {}
    for r in _read_rows(path, "\t"):
        typ = r["typ"].strip()
        out.setdefault(typ, []).append(
            (
                r["datum"].strip(),
                _num(r["viruslast"]),
                int(float(r["n"])) if (r.get("n") or "").strip() not in ("", "NA") else -1,
                _num(r["anteil_bev"]),
            )
        )
    res: Dict[str, Dict[str, np.ndarray]] = {}
    for typ, rows in out.items():
        rows.sort(key=lambda x: x[0])
        res[typ] = {
            "dates": np.asarray([x[0] for x in rows], dtype="U10"),
            "viruslast": np.asarray([x[1] for x in rows], dtype=np.float64),
            "n": np.asarray([x[2] for x in rows], dtype=np.int64),
            "anteil_bev": np.asarray([x[3] for x in rows], dtype=np.float64),
        }
    return res


# --------------------------------------------------------------------------------------
# 2. Clinical hospitalisation triangle (read-only reuse of the sibling artefact)
# --------------------------------------------------------------------------------------
def load_clinical_triangle(path: str | None = None, key: str = "de_00plus") -> Dict[str, np.ndarray]:
    """Load the national DE ``00+`` daily hospitalisation reporting triangle from standalone archive."""
    path = path or DE_ARCHIVE_NPZ
    z = np.load(path, allow_pickle=False)
    arrivals = np.asarray(z[key], dtype=np.float64)
    y_final = np.asarray(z["de_final_80plus"], dtype=np.float64)
    dates = np.asarray(z["dates"], dtype="U10")
    dow = np.asarray(z["dow"], dtype=np.int64)
    assert arrivals.shape[1] == DELAY_MAX + 1, f"unexpected triangle width {arrivals.shape}"
    assert arrivals.shape[0] == y_final.shape[0] == dates.shape[0] == dow.shape[0]
    cum = np.cumsum(arrivals, axis=1)
    return {
        "arrivals": arrivals,
        "cum": cum,
        "y_obs_h": cum[:, -1].copy(),
        "y_final": y_final,
        "dates": dates,
        "dow": dow,
        "delay_max": np.asarray(DELAY_MAX),
    }


def load_de_16state_archive(path: str | None = None, raw_clinical: bool = False) -> Dict[str, np.ndarray]:
    """Load all 16 German Bundesländer paired clinical triangles + causal as-of AMELAG WW log10 loads."""
    path = path or DE_ARCHIVE_NPZ
    z = np.load(path, allow_pickle=False)
    arr_key = "states_raw_00plus" if raw_clinical else "states_00plus"
    arrivals = np.asarray(z[arr_key], dtype=np.float64)
    return {
        "state_names": np.asarray(z["state_names"], dtype="U10"),
        "dates": np.asarray(z["dates"], dtype="U10"),
        "dow": np.asarray(z["dow"], dtype=np.int64),
        "arrivals": arrivals,
        "cum": np.cumsum(arrivals, axis=2),
        "y_final": np.asarray(z["states_final_80plus"], dtype=np.float64),
        "ww_log_asof": np.asarray(z["states_ww_log_asof"], dtype=np.float64),
        "ww_dates": np.asarray(z["states_ww_dates"], dtype="U10"),
        "ww_vl": np.asarray(z["states_ww_vl"], dtype=np.float64),
    }


def load_us_cdc_archive(path: str | None = None) -> Dict[str, np.ndarray]:
    """Load US national + state-level paired CDC NWSS (raw log10) & CDC NHSN hospitalizations."""
    path = path or US_ARCHIVE_NPZ
    z = np.load(path, allow_pickle=False)
    return {
        "weeks": np.asarray(z["weeks"], dtype="U10"),
        "jurisdictions": np.asarray(z["jurisdictions"], dtype="U8"),
        "c19_adm": np.asarray(z["c19_adm"], dtype=np.float64),
        "flu_adm": np.asarray(z["flu_adm"], dtype=np.float64),
        "rsv_adm": np.asarray(z["rsv_adm"], dtype=np.float64),
        "ww_log10": np.asarray(z["ww_log10"], dtype=np.float64),
    }


# --------------------------------------------------------------------------------------
# 3. RKI COVID-19 hospitalisation 7-day incidence series (independent clinical channel)
# --------------------------------------------------------------------------------------
def load_hospital_7d(path: str | None = None) -> Dict[str, np.ndarray]:
    """National (``Bundesland_Id == 00``) ``00+`` 7-day hospitalisation case counts."""
    path = path or os.path.join(DATA_DIR, "Aktuell_Deutschland_COVID-19-Hospitalisierungen.csv")
    rows = [r for r in _read_rows(path, ",") if r["Bundesland_Id"] == "00" and r["Altersgruppe"] == "00+"]
    rows.sort(key=lambda r: r["Datum"])
    return {
        "dates": np.asarray([r["Datum"] for r in rows], dtype="U10"),
        "cases_7d": np.asarray([_num(r["7T_Hospitalisierung_Faelle"]) for r in rows], dtype=np.float64),
        "inc_7d": np.asarray([_num(r["7T_Hospitalisierung_Inzidenz"]) for r in rows], dtype=np.float64),
    }


# --------------------------------------------------------------------------------------
# 4. IfSG notified influenza cases (weekly, national)
# --------------------------------------------------------------------------------------
def load_ifsg_influenza(path: str | None = None) -> Dict[str, np.ndarray]:
    path = path or os.path.join(DATA_DIR, "IfSG_Influenzafaelle.tsv")
    rows = [r for r in _read_rows(path, "\t") if r["Region_Id"] == "00" and r["Altersgruppe"] == "00+"]
    rows.sort(key=lambda r: r["Meldewoche"])
    return {
        "weeks": np.asarray([r["Meldewoche"] for r in rows], dtype="U8"),
        "cases": np.asarray([_num(r["Fallzahl"]) for r in rows], dtype=np.float64),
    }


# --------------------------------------------------------------------------------------
# 5. ARE consultation incidence (syndromic, weekly, by age group, national)
# --------------------------------------------------------------------------------------
ARE_AGES = ("00+", "0-4", "5-14", "15-34", "35-59", "60+")


def load_are(path: str | None = None) -> Dict[str, object]:
    path = path or os.path.join(DATA_DIR, "ARE-Konsultationsinzidenz.tsv")
    rows = [r for r in _read_rows(path, "\t") if r["Bundesland_ID"] == "0"]
    weeks = sorted({r["Kalenderwoche"] for r in rows})
    idx = {w: i for i, w in enumerate(weeks)}
    ages = list(ARE_AGES)
    mat = np.full((len(ages), len(weeks)), np.nan)
    for r in rows:
        a = r["Altersgruppe"]
        if a in ages:
            mat[ages.index(a), idx[r["Kalenderwoche"]]] = _num(r["ARE_Konsultationsinzidenz"])
    return {
        "weeks": np.asarray(weeks, dtype="U8"),
        "age_names": np.asarray(ages, dtype="U8"),
        "values": mat,
    }


# --------------------------------------------------------------------------------------
# 6. Weekly multi-pathogen panel (the object Module B operates on)
# --------------------------------------------------------------------------------------
PATHOGENS = ("SARS-CoV-2", "Influenza A+B", "RSV A/B")


def weekly_from_daily(dates: np.ndarray, values: np.ndarray, reducer: str = "sum") -> Dict[str, float]:
    """Aggregate a strictly-daily series onto ISO weeks (sum by default)."""
    acc: Dict[str, List[float]] = {}
    for d, v in zip(dates, values):
        if not np.isfinite(v):
            continue
        acc.setdefault(iso_week(_dt.date.fromisoformat(str(d))), []).append(float(v))
    if reducer == "sum":
        return {k: float(np.sum(v)) for k, v in acc.items()}
    if reducer == "last":
        return {k: float(v[-1]) for k, v in acc.items()}
    if reducer == "mean":
        return {k: float(np.mean(v)) for k, v in acc.items()}
    raise ValueError(reducer)


def to_weekly_series(
    week_keys: Sequence[str],
    value_map: Dict[str, float],
) -> np.ndarray:
    """Reindex an ISO-week dict onto a fixed, contiguous week key list (NaN when absent)."""
    return np.asarray([value_map.get(k, np.nan) for k in week_keys], dtype=np.float64)


def enumerate_iso_weeks(first: str, last: str) -> List[str]:
    d = iso_week_monday(first)
    end = iso_week_monday(last)
    out = []
    while d <= end:
        out.append(iso_week(d))
        d += _dt.timedelta(days=7)
    return out


def build_multipathogen_panel(
    ww: Dict[str, Dict[str, np.ndarray]] | None = None,
    hosp7: Dict[str, np.ndarray] | None = None,
    ifsg: Dict[str, np.ndarray] | None = None,
    are: Dict[str, object] | None = None,
) -> Dict[str, object]:
    """Build the weekly, per-pathogen (wastewater, clinical) panel used by Module B.

    Clinical reference channels
    ---------------------------
    * ``SARS-CoV-2``  -> weekly sum of the RKI 7-day hospitalisation case counts
      (pathogen-specific, hospital-based, the same surveillance object as the
      Module-A triangle but an independent file/vintage).
    * ``Influenza A+B`` -> IfSG notified laboratory-confirmed influenza (weekly).
    * ``RSV A/B`` -> **no RSV-specific clinical notification file exists among the
      four provided sources.**  The only clinical/syndromic channel available for
      RSV is the ARE consultation incidence restricted to children aged 0-4, in
      which RSV is the dominant aetiology of winter consultations.  This is an
      explicit, honestly-labelled syndromic *proxy*, not an RSV-specific count.
    """
    ww = ww if ww is not None else load_amelag()
    hosp7 = hosp7 if hosp7 is not None else load_hospital_7d()
    ifsg = ifsg if ifsg is not None else load_ifsg_influenza()
    are = are if are is not None else load_are()

    covid_wk = weekly_from_daily(hosp7["dates"], hosp7["cases_7d"], reducer="last")
    flu_wk = {str(w): float(v) for w, v in zip(ifsg["weeks"], ifsg["cases"])}
    are_idx = list(are["age_names"])
    are_04 = are["values"][are_idx.index("0-4")] if "0-4" in are_idx else np.full(len(are["weeks"]), np.nan)
    are_wk = {str(w): float(v) for w, v in zip(are["weeks"], are_04)}

    first = str(ww["SARS-CoV-2"]["dates"][0])
    first_wk = iso_week(_dt.date.fromisoformat(first))
    lasts = [ww[t]["dates"][-1] for t in PATHOGENS]
    last_wk = iso_week(_dt.date.fromisoformat(min(lasts)))
    if str(ifsg["weeks"][0]) > first_wk:
        first_wk = str(ifsg["weeks"][0])
    weeks = enumerate_iso_weeks(first_wk, last_wk)

    tracks: Dict[str, Dict[str, np.ndarray]] = {}
    for p in PATHOGENS:
        wwd = ww[p]["dates"]
        # note: 'viruslast' = raw measured load; the GAM 'vorhersage' column is never touched
        ww_map = {iso_week(_dt.date.fromisoformat(str(d))): float(v) for d, v in zip(wwd, ww[p]["viruslast"])}
        ww_wk = to_weekly_series(weeks, ww_map)
        n_map = {iso_week(_dt.date.fromisoformat(str(d))): int(n) for d, n in zip(wwd, ww[p]["n"])}
        n_wk = np.asarray([n_map.get(k, -1) for k in weeks], dtype=np.int64)
        if p == "SARS-CoV-2":
            cl_wk, cl_name = to_weekly_series(weeks, covid_wk), "RKI COVID-19 hospitalisations (7d cases, national 00+)"
        elif p == "Influenza A+B":
            cl_wk, cl_name = to_weekly_series(weeks, flu_wk), "IfSG notified influenza cases (national 00+)"
        else:
            cl_wk, cl_name = to_weekly_series(weeks, are_wk), "ARE consultation incidence, age 0-4 (syndromic RSV proxy)"
        tracks[p] = {
            "weeks": np.asarray(weeks, dtype="U8"),
            "ww": ww_wk,
            "cl": cl_wk,
            "ww_n_sites": n_wk,
            "cl_name": np.asarray([cl_name], dtype=object),
        }
    return {
        "weeks": np.asarray(weeks, dtype="U8"),
        "pathogens": np.asarray(PATHOGENS, dtype="U16"),
        "tracks": tracks,
        "are_weeks": np.asarray(are["weeks"], dtype="U8"),
        "are_age_names": np.asarray(are["age_names"], dtype="U8"),
        "are_values": np.asarray(are["values"], dtype=np.float64),
    }


# --------------------------------------------------------------------------------------
# 7. Module-A alignment: WW as-of lookup against the clinical triangle calendar
# --------------------------------------------------------------------------------------
def align_ww_to_clinical(
    ww_dates: np.ndarray,
    ww_values: np.ndarray,
    clinical_dates: np.ndarray,
    publication_lag_days: int = 7,
) -> Dict[str, np.ndarray]:
    """For every clinical calendar day ``t`` return the most recent *available* WW datum.

    A WW row labelled ``datum = d`` summarises samples taken Thursday ``d-6`` .. Wednesday
    ``d`` and is published after that week closes.  It is therefore modelled as available
    from calendar day ``d + publication_lag_days`` onwards (default 7 d = one full week,
    the conservative AMELAG reading of "up to two weeks from sampling to publication").
    ``idx[t] == -1`` means "no WW value available yet" and is never silently filled.
    """
    ww_d = np.asarray([str(x) for x in ww_dates])
    order = np.argsort(ww_d)
    ww_d = ww_d[order]
    ww_v = np.asarray(ww_values, dtype=np.float64)[order]
    avail_day = np.asarray(ww_d, dtype="datetime64[D]") + np.timedelta64(int(publication_lag_days), "D")

    clin_day = np.asarray([str(x) for x in clinical_dates], dtype="datetime64[D]")
    idx = (np.searchsorted(avail_day, clin_day, side="right") - 1).astype(np.int64)
    return {
        "ww_index": idx,
        "ww_asof_date": np.asarray([ww_d[i] if i >= 0 else "" for i in idx], dtype="U10"),
        "ww_asof_value": np.asarray([ww_v[i] if i >= 0 else np.nan for i in idx], dtype=np.float64),
        "ww_dates": np.asarray(ww_d, dtype="U10"),
        "ww_values": ww_v,
        "publication_lag_days": np.asarray(publication_lag_days),
    }


def overlap_mask(dates_a: np.ndarray, dates_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact-string intersection of two date arrays (no interpolation, no ffill)."""
    set_b = set(str(x) for x in dates_b)
    ma = np.asarray([str(x) in set_b for x in dates_a])
    set_a = set(str(x) for x in dates_a)
    mb = np.asarray([str(x) in set_a for x in dates_b])
    return ma, mb
