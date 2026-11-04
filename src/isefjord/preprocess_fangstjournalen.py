"""
Preprocessing of Fangstjournalen data for Isefjord.

Usage (script / notebook):

    from preprocess_fangstjournalen import preprocess_fangstjournalen
    df, info = preprocess_fangstjournalen("isefjord_10_years.xlsx")
    # -> writes isefjord_10_years_cleaned.xlsx next to the input file
    # -> df   = cleaned DataFrame (with flag_* columns) to continue working with
    # -> info = dict with 'removed' (deleted rows), 'flagged' (rows with >= 1 flag),
    #           'summary' (counts) and 'unknown_location_additions'

Edit the CONFIG block below before running.
"""
from __future__ import annotations

import datetime as dt
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# CONFIG  -- adjust these
# =============================================================================

# Bounding box covering Isefjord. !!! PLACEHOLDER VALUES - replace with your own !!!
# Rows whose trip "Latitude"/"Longitude" fall outside (or are missing) are deleted.
LAT_MIN, LAT_MAX = 55.65, 56.00
LON_MIN, LON_MAX = 11.60, 12.00

# Coordinates (lat, lon) for the part after "Isefjord / " in "Location name".
# Fill these in by checking a map. Keys are matched case-insensitively.
# Used for two things:
#   1. trips that have NO coordinates at all (no trip coords, no catch coords) get the
#      coordinates of their detailed location name, if it is listed here;
#   2. the location-name-vs-coordinates check (flag_location_mismatch).
# Additions that are not listed here are skipped and reported at the end.
LOCATION_COORDS: dict[str, tuple[float, float]] = {
    # --- Matched to a named place (good confidence) ---
    "Sandskredet":               (55.813323, 11.721216),  # Kongsøre Sandskredet
    "Lommestenen":               (55.851755, 11.714088),
    "Kyndbyværket":              (55.812648, 11.879275),
    "Løserup Strand":            (55.790975, 11.735086),
    "Orø Camping":               (55.786929, 11.793900),  # Orø Strandcamping
    "Skansehage":                (55.952785, 11.786008),
    "Skansehage Strand":         (55.952785, 11.786008),
    "Nakkehage Strand":          (55.904750, 11.741959),
    "Nakke Hage":                (55.904750, 11.741959),
    "Nordhammer Bådelaug":       (55.756245, 11.850166),
    "Hammer Bakke":              (55.757114, 11.865226),  # street centroid
    "Hammergården Strand":       (55.754528, 11.858495),
    "Grønlandshuse":             (55.834339, 11.725402),  # bus stop on Grønlandsvej
    "Tingstedet":                (55.817136, 11.728983),  # Tingstedet Langdysse
    "Alholm":                    (55.915648, 11.894160),
    "Sømer Skov":                (55.793305, 11.874013),

    # --- Approximate (anchored to a nearby feature, so treat as +/- ~1 km) ---
    "Stokkebjerg Strand":        (55.848763, 11.709825),  # Stokkebjerg Skov, on the shore
    "Kongsøre Skov Nord":        (55.817112, 11.721677),  # Kongsøre Skov centroid, "Nord" not resolved
    "Kyndbyværkets Oplagsplads": (55.812648, 11.879275),  # using the plant itself
    "Kyndby Vig":                (55.806111, 11.883591),  # Kyndbyværket Strand, on the bay
    "Kulhuse Veststrand":        (55.934028, 11.906684),  # Kulhuse Strand, not the exact west beach
    "Orø Sydende":               (55.756287, 11.801445),  # Orø Bådelaug, south end of Orø
    "Unnerud Huse":              (55.860175, 11.685566),  # Unnerud locality centroid
    "Næsset Øst":                (55.775000, 11.725000),  # rough: east shore of Næsset peninsula
    "Næsset Vest":               (55.775000, 11.705000),  # rough: west shore of Næsset peninsula

    # --- Couldn't place reliably (no matching place found near Isefjord) ---
    # "Skoven Strand":           (..., ...),
    # "Bavnehøj Strand":         (..., ...),  # search only returned a site on Falster
    # "Store Karlsminde Strand": (..., ...),  # search only returned sites in Germany/Funen
    # "Vejleby Strand":          (..., ...),
    # "Strandhuse":              (..., ...),
    # "Klintebakke":             (..., ...),  # the only match was on the Kattegat coast, not Isefjord
    # "Kyndby Bakker":           (..., ...),
    # "Næsby Strand":            (..., ...),  # only match was near Slagelse
    # "Graudebjerg Strand":      (..., ...),
    # "Djursnæs":                (..., ...),
    # "Rishøj Strand":           (..., ...),
}
LOCATION_MAX_DIST_KM = 2.0          # flag if reported coordinates are further away than this

CAPTURE_TIME_TOLERANCE_MIN = 0      # slack (minutes) around start/end when checking capture time
MAX_REPORT_DELAY_DAYS = 3           # flag if the trip was reported more than this many calendar days after the trip date
MAX_NUMBER_CAUGHT = 10              # flag "Number caught" > this
MAX_FISHING_HOURS = 8               # flag "Hours of fishing" > this
HOURS_VS_WINDOW_TOLERANCE_H = 0.25  # flag if fishing hours exceed (end - start) by more than this (0 = strict)

# Only catches of this species are kept (compared case-insensitively).
SPECIES_KEEP = "Havørred"
# Zero-catch trips have no species, so the species filter normally deletes them as well.
# Set to True to keep trips marked as zero-catch (useful if you need fishing effort / CPUE).
# This also controls trips where ONLY other species were caught: with True they are kept as
# zero-catch trips (one row per trip, catch fields below emptied); with False they are deleted.
KEEP_ZERO_CATCH_TRIPS = True
# Catch-level fields that are emptied when a trip with only other species is converted to a
# zero-catch trip (columns that do not exist in the file are ignored).
ZERO_CATCH_CLEAR_COLUMNS = [
    "species", "n_caught", "catch_bait", "length", "weight", "n_undersize", "n_harvested",
    "secret_catch", "capture_time", "catch_lat", "catch_lon", "photo_link",
]

# Columns to delete (short names, see COLUMN_SPEC). Remove "trip_id" from this list if you
# want to keep it (useful for grouping rows back into trips, since data is one row per catch).
DROP_COLUMNS = [
    "user_id", "trip_id", "location_name", "location_id", "platform",
    "n_harvested", "secret_catch", "capture_time", "photo_link",
    "weather_category", "wind_dir_user", "zero_catch_trip", "target_species",
    "trip_bait", "live_trip", "n_undersize", "catch_lat", "catch_lon", "weight",
    "reported_time", "length",
]

# =============================================================================
# Column recognition
# =============================================================================
# short name -> accepted (lower-case) header starts. Headers are long and messy, so we match on
# the start of the header rather than the full text.
COLUMN_SPEC: list[tuple[str, list[str]]] = [
    ("user_id", ["user id"]),
    ("trip_id", ["trip id"]),
    ("location_name", ["location name"]),
    ("trip_date", ["trip date"]),
    ("location_id", ["location-id", "location id"]),
    ("platform", ["platform"]),
    ("weather_category", ["weather category"]),
    ("air_temp", ["air temperature"]),
    ("wind_speed_ms", ["wind speed"]),
    ("wind_dir_service", ["vinddirection", "winddirection (service"]),
    ("wind_dir_user", ["winddirection user"]),
    ("air_pressure", ["air pressure"]),
    ("humidity", ["humitidy", "humidity"]),
    ("cloud_cover_pct", ["cloud cover"]),
    ("water_temp", ["water temperature"]),
    ("zero_catch_trip", ["zero catch"]),
    ("start_time", ["starting time for trip", "start time"]),
    ("fishing_hours", ["hours of fishing"]),
    ("end_time", ["end time for trip"]),
    ("n_rods", ["number of rods"]),
    ("target_species", ["target species"]),
    ("trip_bait", ["bait used on the trip"]),
    ("live_trip", ["live trip"]),
    ("lat", ["latitude"]),
    ("lon", ["longitude"]),
    ("reported_time", ["time when trip was reported"]),
    ("species", ["species caught"]),
    ("n_caught", ["number caught"]),
    ("length", ["length"]),
    ("weight", ["weight"]),
    ("n_undersize", ["number of fish under minimum size"]),
    ("n_harvested", ["number harvested"]),
    ("catch_bait", ["bait used for the catch"]),
    ("secret_catch", ["secret catch"]),
    ("capture_time", ["time of capture"]),
    ("catch_lat", ["latitude for catch"]),
    ("catch_lon", ["longitude for catch"]),
    ("photo_link", ["link to photo"]),
]

# Needed for the checks below; a clear error is raised if any is not found.
REQUIRED = ["trip_id", "trip_date", "location_name", "lat", "lon", "capture_time",
            "start_time", "end_time", "fishing_hours", "n_caught",
            "zero_catch_trip", "species", "trip_bait", "catch_bait", "catch_lat", "catch_lon",
            "reported_time"]

FLAG_COLUMNS = [
    "flag_zero_catch_inconsistent",
    "flag_partial_catch_coords",
    "flag_location_mismatch",
    "flag_trip_date_mismatch",
    "flag_end_before_start",
    "flag_capture_date",
    "flag_capture_time",
    "flag_high_catch",
    "flag_long_trip",
    "flag_hours_exceed_window",
    "flag_reported_late",
]


# =============================================================================
# Helpers
# =============================================================================
def _norm(text) -> str:
    s = str(text).replace("\u00a0", " ")
    for ch in "\"'\u201c\u201d\u2018\u2019":
        s = s.replace(ch, "")
    return " ".join(s.lower().split())


def _build_rename_map(columns) -> dict[str, str]:
    """Map the real (long) headers to short names."""
    normed = {c: _norm(c) for c in columns}
    rename: dict[str, str] = {}
    used: set = set()

    # pass 1: exact matches (so "Latitude" is not confused with "Latitude for catch ...")
    for short, prefixes in COLUMN_SPEC:
        for col, n in normed.items():
            if col not in used and n in prefixes:
                rename[col] = short
                used.add(col)
                break

    # pass 2: header starts with prefix, longest prefixes first
    pending = [(p, short) for short, prefixes in COLUMN_SPEC for p in prefixes]
    pending.sort(key=lambda x: -len(x[0]))
    for p, short in pending:
        if short in rename.values():
            continue
        for col, n in normed.items():
            if col not in used and n.startswith(p):
                rename[col] = short
                used.add(col)
                break
    return rename


def _is_empty(s: pd.Series) -> pd.Series:
    """True for NaN / None / blank strings."""
    return s.isna() | s.astype("string").str.strip().eq("").fillna(False)


def _norm_species(v) -> str:
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return ""
    return unicodedata.normalize("NFC", str(v)).strip().casefold()


def _split_off(df: pd.DataFrame, keep: pd.Series, reason):
    """Return (kept rows, removed rows with a 'removal_reason' column)."""
    removed = df[~keep].copy()
    reason = pd.Series(reason, index=df.index)
    removed.insert(0, "removal_reason", reason[~keep])
    return df[keep].copy(), removed


def _to_numeric(s: pd.Series) -> pd.Series:
    """Numeric conversion that also copes with Danish decimal commas."""
    if s.dtype == object or str(s.dtype).startswith("string"):
        s = s.astype(str).str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def _to_datetime(s: pd.Series) -> pd.Series:
    """Parse datetimes; handles real datetimes and strings like '12/18/2025  3:28:00 PM'."""
    formats = ["%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y"]

    def conv(v):
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            return pd.NaT
        if isinstance(v, (dt.datetime, pd.Timestamp)):
            return pd.Timestamp(v)
        if isinstance(v, dt.date):
            return pd.Timestamp(v)
        if isinstance(v, str):
            v = " ".join(v.split())
            if not v:
                return pd.NaT
            for f in formats:
                try:
                    return pd.Timestamp(dt.datetime.strptime(v, f))
                except ValueError:
                    pass
        return pd.to_datetime(v, errors="coerce")

    return pd.to_datetime(s.map(conv))


def _duration_hours(s: pd.Series) -> pd.Series:
    """
    'Hours of fishing' -> float hours. Excel stores durations as time values, so a cell shown as
    2:30 (or '2:30:00 AM' in US display) means 2.5 h and 12:00 PM means 12 h.
    Accepts time, timedelta, datetime on Excel's 1899/1900 base date, 'H:MM(:SS) (AM/PM)' strings;
    plain numbers are taken to already be hours.
    """
    base = dt.datetime(1899, 12, 30)

    def conv(v):
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            return np.nan
        if isinstance(v, (dt.timedelta, pd.Timedelta)):
            return v.total_seconds() / 3600
        if isinstance(v, dt.datetime):
            if v.year < 1905:   # Excel time/duration on its base date (also covers 24h+ values)
                return (v - base).total_seconds() / 3600
            return v.hour + v.minute / 60 + v.second / 3600
        if isinstance(v, dt.time):
            return v.hour + v.minute / 60 + v.second / 3600
        if isinstance(v, (int, float, np.number)):
            return float(v)
        if isinstance(v, str):
            v = v.strip().replace(",", ".")
            try:
                return float(v)
            except ValueError:
                ts = pd.to_datetime(v, errors="coerce")
                if pd.isna(ts):
                    return np.nan
                return ts.hour + ts.minute / 60 + ts.second / 3600
        return np.nan

    return s.map(conv).astype(float)


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(lambda x: np.radians(np.asarray(x, dtype=float)),
                                 (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


def _location_reference(location_name: pd.Series):
    """
    Detailed location (text after '/') and its reference coordinates from LOCATION_COORDS.
    Returns (addition, ref, ref_lat, ref_lon); ref_* are NaN where the addition is not listed.
    """
    addition = location_name.map(
        lambda v: v.split("/", 1)[1].strip() if isinstance(v, str) and "/" in v else None
    ).astype("string")
    lookup = {k.strip().casefold(): tuple(v) for k, v in LOCATION_COORDS.items()
              if v is not None and not any(pd.isna(x) for x in v)}
    ref = addition.str.casefold().map(lookup)
    ref_lat = ref.map(lambda t: t[0] if isinstance(t, tuple) else np.nan).astype(float)
    ref_lon = ref.map(lambda t: t[1] if isinstance(t, tuple) else np.nan).astype(float)
    return addition, ref, ref_lat, ref_lon


def _write_sheet(writer, df: pd.DataFrame, name: str) -> None:
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    df.to_excel(writer, sheet_name=name, index=False)
    ws = writer.sheets[name]
    ws.freeze_panes = "A2"
    if ws.max_row > 1 and ws.max_column > 0:
        ws.auto_filter.ref = ws.dimensions
    for i, col in enumerate(df.columns, start=1):
        ws.cell(row=1, column=i).font = Font(name="Arial", bold=True)
        width = min(max(len(str(col)), 10) + 2, 40)
        ws.column_dimensions[get_column_letter(i)].width = width
        if str(col) in ("trip_date", "Trip date"):
            for r in range(2, ws.max_row + 1):
                ws.cell(row=r, column=i).number_format = "yyyy-mm-dd"


# =============================================================================
# Main function
# =============================================================================
def preprocess_fangstjournalen(
    input_path,
    output_path=None,
    sheet_name=0,
    rename_columns: bool = True,
):
    """
    Clean the Fangstjournalen Excel export for Isefjord.

    Steps (in this order)
    ---------------------
    1. Zero-catch check (on ALL rows, before anything is deleted): 'zero_catch_trip' marked
       but 'n_caught' filled, or not marked but 'n_caught' empty -> flag_zero_catch_inconsistent.
    2. Keep only SPECIES_KEEP (Havørred); other species are deleted. Trips where ONLY other
       species were caught are not deleted but converted to a zero-catch trip (one row per trip;
       species, n_caught, catch_bait and the other fields in ZERO_CATCH_CLEAR_COLUMNS emptied).
    3. Catch coordinates (catch_lat / catch_lon) overwrite lat / lon where present.
    3b. Trips with no coordinates at all (no trip, no catch coordinates) get the coordinates of
       their detailed location name if it is listed in LOCATION_COORDS (coords_from_location).
    4. Where n_caught is filled but catch_bait is empty, catch_bait is copied from trip_bait.
    5. Delete rows whose lat/lon are missing, outside the Isefjord box, or reported before the trip date.
    6. Flag (each check is skipped when the values it needs are missing):
       - location name far from coordinates;
       - trip date matches neither the date of the start time nor of the end time;
       - end time (date + time) not after start time (date + time);
       - capture time outside start/end (date-only captures: date outside start/end dates;
         without a complete start/end pair: capture date must equal the trip date);
       - n_caught > MAX_NUMBER_CAUGHT; fishing hours > MAX_FISHING_HOURS;
       - fishing hours longer than the start->end window;
       - trip reported more than MAX_REPORT_DELAY_DAYS calendar days after the trip date.
    7. Delete unwanted columns (DROP_COLUMNS) and write the Excel file
       (sheets: Cleaned, Flagged, Removed, Species removed, Summary).

    Parameters
    ----------
    input_path : path to the raw .xlsx
    output_path : where to write the cleaned .xlsx (default: <input>_cleaned.xlsx)
    sheet_name : sheet to read (default: first sheet)
    rename_columns : True -> short column names (trip_date, lat, lon, n_caught, ...);
                     False -> keep the original long headers.

    Returns
    -------
    df_clean : cleaned DataFrame (including flag_* columns)
    info : dict with 'removed' (all deleted rows incl. species filter), 'flagged', 'summary',
           'unknown_location_additions', 'species_removed', 'unexpected_zero_catch_values',
           'missing_coords_unknown_locations' (location names of coordinate-less trips that are
           not in LOCATION_COORDS)
    """
    input_path = Path(input_path)
    output_path = Path(output_path) if output_path else input_path.with_name(input_path.stem + "_cleaned.xlsx")

    raw = pd.read_excel(input_path, sheet_name=sheet_name)
    rename_map = _build_rename_map(raw.columns)
    df = raw.rename(columns=rename_map)

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(
            f"Could not find these columns in the file: {missing}. "
            f"Recognised headers: {rename_map}"
        )

    n_start = len(df)
    df.insert(0, "source_row", df.index + 2)   # row number in the original Excel sheet

    # ---- basic type conversion ----------------------------------------------------------
    for c in ["lat", "lon", "catch_lat", "catch_lon", "n_caught"]:
        df[c] = _to_numeric(df[c])
    df["fishing_hours"] = _duration_hours(df["fishing_hours"]).round(4)
    df["trip_date"] = _to_datetime(df["trip_date"]).dt.normalize()
    df["catch_bait"] = df["catch_bait"].astype(object)

    removed_parts = []

    # ---- 1. zero-catch consistency (must happen BEFORE the species filter) --------------
    zc_marked = ~_is_empty(df["zero_catch_trip"])
    zc_values = df.loc[zc_marked, "zero_catch_trip"].astype(str).str.strip().str.lower()
    unexpected_zc = zc_values[zc_values != "x"].value_counts()
    has_count = df["n_caught"].notna()
    zc_marked_but_caught = int((zc_marked & has_count).sum())
    zc_unmarked_no_catch = int((~zc_marked & ~has_count).sum())
    df["flag_zero_catch_inconsistent"] = (zc_marked & has_count) | (~zc_marked & ~has_count)

    # ---- 2. species filter ------------------------------------------------------------
    sp = df["species"].map(_norm_species)
    is_target = sp == _norm_species(SPECIES_KEEP)
    is_other = (sp != "") & ~is_target

    # trips where only other species were caught -> keep ONE row per trip as a zero-catch trip
    trip_key = (df["trip_id"].astype("string").str.strip()
                .where(~_is_empty(df["trip_id"]), "row_" + df["source_row"].astype(str)))
    trip_has_target = is_target.groupby(trip_key).transform("any")
    trip_only_other = is_other & ~trip_has_target & KEEP_ZERO_CATCH_TRIPS
    convert = pd.Series(False, index=df.index)
    convert.loc[trip_only_other] = ~trip_key[trip_only_other].duplicated()
    df["converted_to_zero_catch"] = convert

    keep = is_target | convert
    if KEEP_ZERO_CATCH_TRIPS:
        keep = keep | zc_marked
    species_removed = df.loc[~keep, "species"].fillna("(empty)").astype(str).value_counts()
    species_removed.index.name = "species"
    removal_reason_species = np.where(
        sp == "", "no species reported",
        np.where(trip_only_other, "other species (trip kept as zero-catch)", "other species"))
    df, rem = _split_off(df, keep, removal_reason_species)
    removed_parts.append(rem)

    # empty the catch fields of the converted trips (before the coordinates step below)
    conv = df["converted_to_zero_catch"]
    for c in ZERO_CATCH_CLEAR_COLUMNS:
        if c in df.columns:
            df[c] = df[c].mask(conv)
    df["zero_catch_trip"] = df["zero_catch_trip"].astype(object).where(~conv, "x")

    # ---- 3. catch coordinates override trip coordinates ---------------------------------
    has_clat, has_clon = df["catch_lat"].notna(), df["catch_lon"].notna()
    df["coords_from_catch"] = has_clat | has_clon
    df["flag_partial_catch_coords"] = has_clat ^ has_clon   # only one of lat/lon was given
    df["lat"] = df["catch_lat"].where(has_clat, df["lat"])
    df["lon"] = df["catch_lon"].where(has_clon, df["lon"])

    # ---- 3b. no coordinates at all -> use the detailed location name --------------------
    no_coords = df["lat"].isna() & df["lon"].isna()
    loc_addition, _, loc_lat, loc_lon = _location_reference(df["location_name"])
    from_location = no_coords & loc_lat.notna() & loc_lon.notna()
    df["coords_from_location"] = from_location
    df["lat"] = df["lat"].where(~from_location, loc_lat)
    df["lon"] = df["lon"].where(~from_location, loc_lon)
    missing_coords_unknown = loc_addition[no_coords & ~from_location & loc_addition.notna()].value_counts()
    missing_coords_unknown.index.name = "location addition"

    # ---- 4. fill empty catch_bait from trip_bait ----------------------------------------
    need_bait = df["n_caught"].notna() & _is_empty(df["catch_bait"]) & ~_is_empty(df["trip_bait"])
    df["catch_bait_from_trip"] = need_bait
    df.loc[need_bait, "catch_bait"] = df.loc[need_bait, "trip_bait"]

    # ---- 5. area filter & reported-before-trip removal ----------------------------------
    reported = _to_datetime(df["reported_time"])
    has_trip_date = df["trip_date"].notna()
    can_check_report = has_trip_date & reported.notna()
    report_delay_days = (reported.dt.normalize() - df["trip_date"]).dt.days
    reported_before_trip = can_check_report & (report_delay_days < 0)

    coords_missing = df["lat"].isna() | df["lon"].isna()
    inside = df["lat"].between(LAT_MIN, LAT_MAX) & df["lon"].between(LON_MIN, LON_MAX)

    valid_rows = inside & ~reported_before_trip
    removal_reason = np.where(
        reported_before_trip,
        "reported before trip date",
        np.where(coords_missing, "missing coordinates", "outside Isefjord area")
    )
    df, rem = _split_off(df, valid_rows, removal_reason)
    removed_parts.append(rem)
    area_removed = rem
    df = df.reset_index(drop=True)

    # ---- 6a. location name vs coordinates ---------------------------------------------
    addition, ref, ref_lat, ref_lon = _location_reference(df["location_name"])

    unknown = addition[addition.notna() & ref.isna()].value_counts()
    df["location_dist_km"] = _haversine_km(df["lat"], df["lon"], ref_lat, ref_lon).round(2)
    df["flag_location_mismatch"] = (df["location_dist_km"] > LOCATION_MAX_DIST_KM).fillna(False)

    # ---- 6b. trip date / start / end / capture time / reporting time --------------------
    tol = pd.Timedelta(minutes=CAPTURE_TIME_TOLERANCE_MIN)
    start_dt = _to_datetime(df["start_time"])
    end_dt = _to_datetime(df["end_time"])
    capture = _to_datetime(df["capture_time"])

    has_start, has_end = start_dt.notna(), end_dt.notna()
    has_both = has_start & has_end
    has_capture = capture.notna()
    has_time = has_capture & (capture != capture.dt.normalize())   # date only -> midnight

    # (i) trip date must equal the date of the start time or of the end time
    matches_start = start_dt.dt.normalize() == df["trip_date"]
    matches_end = end_dt.dt.normalize() == df["trip_date"]
    date_checkable = has_trip_date & (has_start | has_end)
    date_ok = (has_start & matches_start) | (has_end & matches_end)
    df["flag_trip_date_mismatch"] = date_checkable & ~date_ok

    # (ii) end (date + time) must be after start (date + time)
    df["flag_end_before_start"] = has_both & (end_dt <= start_dt)

    # the checks below only make sense when the start->end window itself is valid
    valid_window = has_both & (end_dt > start_dt)
    df["trip_window_h"] = ((end_dt - start_dt).dt.total_seconds() / 3600).where(valid_window).round(2)

    # (iii) capture time must fall within start/end (date + time)
    in_window = (capture >= start_dt - tol) & (capture <= end_dt + tol)
    date_in_window = ((capture.dt.normalize() >= start_dt.dt.normalize())
                      & (capture.dt.normalize() <= end_dt.dt.normalize()))
    df["flag_capture_time"] = has_time & valid_window & ~in_window
    capture_date_vs_window = has_capture & ~has_time & valid_window & ~date_in_window
    capture_date_vs_trip = (has_capture & has_trip_date & ~has_both
                            & (capture.dt.normalize() != df["trip_date"]))
    df["flag_capture_date"] = capture_date_vs_window | capture_date_vs_trip

    # (v) reporting time: at most MAX_REPORT_DELAY_DAYS calendar days after it
    df["flag_reported_late"] = can_check_report & (report_delay_days > MAX_REPORT_DELAY_DAYS)

    # ---- 6c. very high catches / very long trips / hours vs window ---------------------
    df["flag_high_catch"] = df["n_caught"] > MAX_NUMBER_CAUGHT
    df["flag_long_trip"] = df["fishing_hours"] > MAX_FISHING_HOURS
    # (iv) fishing hours can never exceed the start->end window
    df["flag_hours_exceed_window"] = (
        valid_window & (df["fishing_hours"] > df["trip_window_h"] + HOURS_VS_WINDOW_TOLERANCE_H)
    ).fillna(False)

    for c in FLAG_COLUMNS:
        df[c] = df[c].astype(bool)
    df["flag_any"] = df[FLAG_COLUMNS].any(axis=1)
    reasons = pd.Series("", index=df.index)
    for c in FLAG_COLUMNS:
        reasons = reasons + np.where(df[c], c.replace("flag_", "") + "; ", "")
    df["flag_reasons"] = reasons.str.rstrip("; ")

    flagged = df[df["flag_any"]].copy()

    # ---- 7. drop columns -----------------------------------------------------------
    df = df.drop(columns=DROP_COLUMNS, errors="ignore")
    flagged = flagged.drop(columns=DROP_COLUMNS, errors="ignore")

    removed_all = pd.concat(removed_parts, ignore_index=True)
    removed_sheet = area_removed.reset_index(drop=True)
    if not rename_columns:
        inverse = {v: k for k, v in rename_map.items()}
        df = df.rename(columns=inverse)
        flagged = flagged.rename(columns=inverse)
        removed_all = removed_all.rename(columns=inverse)
        removed_sheet = removed_sheet.rename(columns=inverse)

    # ---- summary -------------------------------------------------------------------
    n_species_removed = int(species_removed.sum())
    summary = pd.DataFrame(
        [("Rows in input", n_start),
         ("Zero-catch check (all rows): marked but n_caught filled", zc_marked_but_caught),
         ("Zero-catch check (all rows): not marked but n_caught empty", zc_unmarked_no_catch),
         (f"Rows removed: species is not {SPECIES_KEEP}", n_species_removed),
         ("Trips converted to zero-catch (only other species caught)", int(df["converted_to_zero_catch"].sum())),
         ("Rows removed: missing coordinates", int((area_removed["removal_reason"] == "missing coordinates").sum())),
         ("Rows removed: outside Isefjord area", int((area_removed["removal_reason"] == "outside Isefjord area").sum())),
         ("Rows removed: reported before trip date", int((area_removed["removal_reason"] == "reported before trip date").sum())),
         ("Rows kept", len(df)),
         ("Rows where catch coordinates replaced trip coordinates", int(df["coords_from_catch"].sum())),
         ("Rows where coordinates were assigned from location name", int(df["coords_from_location"].sum())),
         ("Rows where catch_bait was copied from trip_bait", int(df["catch_bait_from_trip"].sum()))]
        + [(c, int(df[c].sum())) for c in FLAG_COLUMNS]
        + [("Rows with at least one flag", int(df["flag_any"].sum()))],
        columns=["Item", "Count"],
    )

    # ---- write Excel ---------------------------------------------------------------
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        _write_sheet(writer, df, "Cleaned")
        _write_sheet(writer, flagged, "Flagged")
        _write_sheet(writer, removed_sheet, "Removed")
        _write_sheet(writer, species_removed.reset_index(name="rows"), "Species removed")
        _write_sheet(writer, summary, "Summary")

    print(summary.to_string(index=False))
    if len(unexpected_zc):
        print("\nzero_catch_trip contains values other than 'x' (all treated as 'marked'):")
        print(unexpected_zc.to_string())
    if len(unknown):
        print("\nLocation additions with no coordinates in LOCATION_COORDS "
              "(location check skipped for these):")
        print(unknown.to_string())
    if len(missing_coords_unknown):
        print("\nTrips with no coordinates whose location name is not in LOCATION_COORDS "
              "(could not be located, so they were removed):")
        print(missing_coords_unknown.to_string())
    print(f"\nWritten: {output_path}")

    info = {
        "removed": removed_all,
        "flagged": flagged,
        "summary": summary,
        "unknown_location_additions": unknown,
        "species_removed": species_removed,
        "unexpected_zero_catch_values": unexpected_zc,
        "missing_coords_unknown_locations": missing_coords_unknown,
    }
    return df, info


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        sys.exit("Usage: python preprocess_fangstjournalen.py input.xlsx [output.xlsx]")
    preprocess_fangstjournalen(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)