"""Download and prepare NOAA NCEI Level 2 Science-Quality GOES Flare Report.

Source directory:
    https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/multi/l2/data/xrsf-l2-flrpt_science/

Documentation:
    https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes16/l2/docs/GOES_Flare_Report_ReadMe.pdf
"""

from __future__ import annotations

import argparse
import os
import re
from io import StringIO
from typing import Iterable, Optional
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

NOAA_BASE_URL = (
    "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/"
    "goes/multi/l2/data/xrsf-l2-flrpt_science/"
)
NOAA_CSV_URL = urljoin(NOAA_BASE_URL, "csv/")

MISSION_FILE_RE = re.compile(
    r"^sci_xrsf-l2-flrpt_geo_s(\d{8})_e(\d{8})_v(\d+)-(\d+)-(\d+)\.csv$"
)
YEARLY_FILE_RE = re.compile(
    r"^sci_xrsf-l2-flrpt_geo_y(\d{4})_v(\d+)-(\d+)-(\d+)\.csv$"
)

# Candidate column names in NOAA CSV mapped to SuryaBench standard names.
STANDARD_COLUMN_CANDIDATES: dict[str, tuple[str, ...]] = {
    "event_starttime": ("event_starttime", "start_time", "event_start"),
    "event_peaktime": ("event_peaktime", "time", "peak_time", "event_peak"),
    "event_endtime": ("event_endtime", "end_time", "event_end"),
    "fl_goescls": ("fl_goescls", "flare_class", "goes_class"),
}

REQUIRED_STANDARD_COLUMNS = ("event_starttime", "fl_goescls")


def _build_session(retries: int = 3, backoff_factor: float = 1.5) -> requests.Session:
    """Create a requests session with retry/backoff for slow NOAA responses."""
    session = requests.Session()
    retry = Retry(
        total=retries,
        connect=retries,
        read=retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _list_csv_links(
    directory_url: str,
    timeout: int = 60,
    session: Optional[requests.Session] = None,
) -> list[tuple[str, str]]:
    """Return ``(filename, full_url)`` pairs for CSV files in an Apache directory index."""
    if not directory_url.endswith("/"):
        directory_url += "/"

    client = session or _build_session()
    response = client.get(directory_url, timeout=timeout)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    links: list[tuple[str, str]] = []
    seen: set[str] = set()

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        filename = os.path.basename(href.rstrip("/"))
        if not filename.endswith(".csv") or filename in seen:
            continue
        seen.add(filename)
        links.append((filename, urljoin(directory_url, href)))

    return links


def discover_catalog_files(
    catalog_url: str = NOAA_CSV_URL,
    source: str = "auto",
    start: Optional[str] = None,
    end: Optional[str] = None,
    timeout: int = 60,
) -> list[tuple[str, str]]:
    """Discover the latest NOAA Level 2 flare report CSV file(s).

    Parameters
    ----------
    catalog_url : str
        Directory URL containing ``sci_xrsf-l2-flrpt_geo_*.csv`` files.
    source : {'auto', 'mission', 'yearly'}
        - ``'mission'``: pick the single latest mission-length CSV.
        - ``'yearly'``: pick the latest version of each yearly CSV in range.
        - ``'auto'``: prefer mission-length CSV, fall back to yearly CSVs.
    start, end : str, optional
        Date bounds used to filter yearly files when yearly mode is selected.
    timeout : int
        HTTP request timeout in seconds.
    """
    if source not in {"auto", "mission", "yearly"}:
        raise ValueError(f"Unsupported source mode: {source!r}")

    candidate_urls = [catalog_url]
    if catalog_url.rstrip("/") == NOAA_CSV_URL.rstrip("/"):
        candidate_urls.append(NOAA_BASE_URL)

    links: list[tuple[str, str]] = []
    used_url: Optional[str] = None
    last_error: Optional[Exception] = None

    session = _build_session()
    for url in candidate_urls:
        try:
            found = _list_csv_links(url, timeout=timeout, session=session)
        except requests.RequestException as exc:
            last_error = exc
            continue
        if found:
            links = found
            used_url = url
            break

    if not links:
        raise RuntimeError(
            f"No CSV files found under {candidate_urls}. Last error: {last_error}"
        )

    print(f"Found {len(links)} CSV file(s) at {used_url}")

    # Collect mission-length candidates sorted by (end_date, version).
    mission_candidates: list[tuple[tuple[str, int, int, int], str, str]] = []
    yearly_candidates: dict[int, tuple[tuple[int, int, int], str, str]] = {}

    for filename, file_url in links:
        m_mission = MISSION_FILE_RE.match(filename)
        if m_mission:
            _sdate, edate, major, minor, patch = m_mission.groups()
            key = (edate, int(major), int(minor), int(patch))
            mission_candidates.append((key, filename, file_url))
            continue

        m_yearly = YEARLY_FILE_RE.match(filename)
        if m_yearly:
            year_s, major, minor, patch = m_yearly.groups()
            year = int(year_s)
            version = (int(major), int(minor), int(patch))
            prev = yearly_candidates.get(year)
            if prev is None or version > prev[0]:
                yearly_candidates[year] = (version, filename, file_url)

    if source in {"auto", "mission"} and mission_candidates:
        mission_candidates.sort(key=lambda item: item[0], reverse=True)
        _, filename, file_url = mission_candidates[0]
        return [(filename, file_url)]

    if source == "mission":
        raise RuntimeError(
            f"No mission-length CSV matching {MISSION_FILE_RE.pattern} found at {used_url}."
        )

    if not yearly_candidates:
        raise RuntimeError(
            f"No yearly CSV matching {YEARLY_FILE_RE.pattern} found at {used_url}."
        )

    start_year = pd.to_datetime(start).year if start else min(yearly_candidates)
    end_year = pd.to_datetime(end).year if end else max(yearly_candidates)

    selected = [
        (filename, file_url)
        for year, (_, filename, file_url) in sorted(yearly_candidates.items())
        if start_year <= year <= end_year
    ]
    if not selected:
        raise RuntimeError(
            f"No yearly CSV files available for years {start_year}-{end_year} "
            f"(available: {min(yearly_candidates)}-{max(yearly_candidates)})."
        )

    return selected


def download_csv(
    url: str,
    save_path: Optional[str] = None,
    timeout: int = 120,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """Download a CSV file from NOAA NCEI and return it as a DataFrame."""
    print(f"Downloading {url} ...")
    client = session or _build_session()
    response = client.get(url, timeout=timeout)
    response.raise_for_status()

    if save_path is not None:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(save_path, "wb") as f:
            f.write(response.content)
        print(f"Saved raw file to {save_path}")

    return pd.read_csv(StringIO(response.text))


def _find_column(columns: Iterable[str], candidates: tuple[str, ...]) -> Optional[str]:
    lower_map = {col.strip().lower(): col for col in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def normalize_catalog(
    df: pd.DataFrame,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """Standardize core columns for SuryaBench while keeping all raw NOAA columns."""
    df = df.copy()
    df.columns = [col.strip() for col in df.columns]

    print(f"Raw NOAA columns ({len(df.columns)}): {list(df.columns)}")

    rename_map: dict[str, str] = {}
    missing_required: list[str] = []

    for std_name, candidates in STANDARD_COLUMN_CANDIDATES.items():
        matched = _find_column(df.columns, candidates)
        if matched is None:
            if std_name in REQUIRED_STANDARD_COLUMNS:
                missing_required.append(f"{std_name} (tried {candidates})")
            continue
        if matched != std_name:
            if std_name in df.columns:
                continue
            rename_map[matched] = std_name

    if missing_required:
        raise ValueError(
            "Required column(s) not found in NOAA flare report CSV: "
            + ", ".join(missing_required)
            + f". Available columns: {list(df.columns)}"
        )

    if rename_map:
        print(f"Renaming columns for compatibility: {rename_map}")
        df = df.rename(columns=rename_map)

    for col in ("event_starttime", "event_peaktime", "event_endtime"):
        if col in df.columns:
            parsed = pd.to_datetime(df[col], errors="coerce", format="mixed", utc=True)
            df[col] = parsed.dt.tz_localize(None)

    if "fl_goescls" in df.columns:
        mask = df["fl_goescls"].notna()
        df.loc[mask, "fl_goescls"] = (
            df.loc[mask, "fl_goescls"].astype(str).str.strip().str.upper()
        )
        missing_cls = int((~mask).sum())
        if missing_cls > 0:
            print(f"Warning: {missing_cls} row(s) have missing fl_goescls values.")

    if start is not None:
        start_ts = pd.to_datetime(start)
        df = df[df["event_starttime"] >= start_ts]

    if end is not None:
        end_ts = pd.to_datetime(end)
        # If end is date-only (00:00:00), include the entire end day.
        if (
            end_ts.hour == 0
            and end_ts.minute == 0
            and end_ts.second == 0
            and len(end.strip()) <= 10
        ):
            end_ts = end_ts + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        df = df[df["event_starttime"] <= end_ts]

    df = df.sort_values("event_starttime").drop_duplicates().reset_index(drop=True)

    # Put core SuryaBench columns first for readability; preserve all others.
    front_cols = [c for c in STANDARD_COLUMN_CANDIDATES if c in df.columns]
    other_cols = [c for c in df.columns if c not in front_cols]
    df = df[front_cols + other_cols]

    # Match timestamp format expected by flare_index_creator.py.
    for col in ("event_starttime", "event_peaktime", "event_endtime"):
        if col in df.columns:
            df[col] = df[col].dt.strftime("%Y-%m-%d %H:%M:%S")

    return df


def fetch_noaa_flare_catalog(
    output_path: str = "./flare/flare_catalog.csv",
    start: Optional[str] = None,
    end: Optional[str] = None,
    catalog_url: str = NOAA_CSV_URL,
    source: str = "auto",
    raw_dir: Optional[str] = None,
    normalize: bool = True,
    timeout: int = 120,
) -> pd.DataFrame:
    """Download the latest NOAA NCEI Level 2 flare report and save it as CSV."""
    files = discover_catalog_files(
        catalog_url=catalog_url,
        source=source,
        start=start,
        end=end,
        timeout=min(timeout, 60),
    )

    print(f"Selected {len(files)} file(s):")
    for filename, _ in files:
        print(f"  - {filename}")

    session = _build_session()
    frames: list[pd.DataFrame] = []
    for filename, file_url in files:
        raw_path = os.path.join(raw_dir, filename) if raw_dir else None
        frames.append(
            download_csv(file_url, save_path=raw_path, timeout=timeout, session=session)
        )

    df = pd.concat(frames, ignore_index=True)
    print(f"Loaded {len(df)} total raw flare record(s).")

    if normalize:
        df = normalize_catalog(df, start=start, end=end)
        print(f"Prepared {len(df)} record(s) after normalization/filtering.")

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved NOAA Level 2 flare catalog to {output_path}")

    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the latest NOAA NCEI GOES Level 2 science-quality flare report."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./flare/flare_catalog.csv",
        help="Path to save the output CSV catalog.",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help="Optional start date/time filter (inclusive), e.g. 2010-05-01. Default: no lower bound (full catalog).",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=None,
        help="Optional end date/time filter (inclusive), e.g. 2024-12-31. Default: no upper bound (full catalog).",
    )
    parser.add_argument(
        "--catalog_url",
        type=str,
        default=NOAA_CSV_URL,
        help="NOAA NCEI directory URL for xrsf-l2-flrpt_science CSV files.",
    )
    parser.add_argument(
        "--source",
        type=str,
        choices=("auto", "mission", "yearly"),
        default="auto",
        help="Download mission-length file, yearly files, or auto (prefer mission-length).",
    )
    parser.add_argument(
        "--raw_dir",
        type=str,
        default=None,
        help="Optional directory to also save the raw downloaded NOAA CSV file(s).",
    )
    parser.add_argument(
        "--no_normalize",
        action="store_true",
        help="Save raw NOAA columns without renaming columns or filtering dates.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="HTTP timeout in seconds for CSV downloads.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    fetch_noaa_flare_catalog(
        output_path=args.output,
        start=args.start or None,
        end=args.end or None,
        catalog_url=args.catalog_url,
        source=args.source,
        raw_dir=args.raw_dir,
        normalize=not args.no_normalize,
        timeout=args.timeout,
    )
