"""Aggregate archive starts into a regular local clock, retaining quality flags."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import pandas as pd


def key(col):
    return col.strip().lower().replace(" ", "_")


def aggregate_month(path, month):
    period = pd.Period(month, freq="M")
    grid = pd.date_range(period.start_time, period.end_time, freq="h")
    counts = pd.Series(0, index=grid, dtype="int64")
    seen = set()
    rows = invalid = outside = duplicates = 0
    with ZipFile(path) as z:
        members = [n for n in z.namelist() if n.lower().endswith(".csv")
                   and not n.startswith("__MACOSX/") and not Path(n).name.startswith("._")]
        if not members:
            raise ValueError(f"No trip CSV in {month}")
        for member in members:
            with z.open(member) as stream:
                chunks = pd.read_csv(stream, chunksize=100_000, dtype=str,
                                     usecols=lambda c: key(c) in {"start_date","started_at","ride_id"})
                for chunk in chunks:
                    chunk.columns = chunk.columns.map(key)
                    col = next((c for c in ("started_at","start_date") if c in chunk), None)
                    if col is None:
                        raise ValueError(f"Unknown timestamp schema in {member}")
                    rows += len(chunk)
                    start = pd.to_datetime(chunk[col], errors="coerce", format="mixed")
                    if start.dt.tz is not None:
                        start = start.dt.tz_convert("America/New_York").dt.tz_localize(None)
                    invalid += int(start.isna().sum())
                    inside = start.between(period.start_time, period.end_time)
                    outside += int((start.notna() & ~inside).sum())
                    if "ride_id" in chunk:
                        ids = chunk.loc[inside,"ride_id"].str.strip().replace("",pd.NA)
                        dup = ids.notna() & (ids.duplicated() | ids.isin(seen))
                        seen.update(ids.dropna())
                        duplicates += int(dup.sum())
                        inside.loc[dup[dup].index] = False
                    freq = start[inside].dt.floor("h").value_counts()
                    counts.loc[freq.index] += freq
    retained = int(counts.sum())
    if not retained or retained + outside + invalid + duplicates != rows:
        raise ValueError(f"Row reconciliation failed in {month}")
    audit = dict(month=month, rows=rows, invalid=invalid, outside=outside,
                 duplicates=duplicates, retained=retained, unique_ids=len(seen))
    return counts, audit


def prepare(counts):
    idx = counts.index
    if not idx.equals(pd.date_range(idx.min(), idx.max(), freq="h")):
        raise ValueError("Expected a complete, ordered hourly grid")
    clock = idx.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
    frame = counts.to_frame("raw_count")
    frame.index.name = "local_hour"
    frame["quality"] = "observed"
    frame.loc[counts.eq(0), "quality"] = "unverified_empty"
    frame.loc[clock.isna(), "quality"] = "clock_change"
    frame["observed"] = frame.quality.eq("observed")
    y = frame["count"] = counts.where(frame.observed)
    # Shift before calculating the median so later counts cannot leak into history.
    typical = y.groupby(idx.hour).transform(lambda g: g.shift().expanding().median())
    frame["history_count"] = y.fillna(y.shift(168)).fillna(typical)
    frame["imputed"] = ~frame.observed & frame.history_count.notna()
    days = idx[::24]
    origins = pd.DataFrame(index=days.rename("origin"))
    origins["history_start"] = days - pd.Timedelta(hours=336)
    origins["last_target"] = days + pd.Timedelta(hours=23)
    origins["complete_history"] = frame.history_count.shift().rolling(336).sum().loc[days].notna()
    origins["complete_target"] = frame.observed.resample("D").min()
    origins["eligible"] = origins.complete_target & origins.complete_history
    origins["split"] = ["train" if d.year < 2024 else
                        {2024:"development", 2025:"confirmation", 2026:"test"}[d.year]
                        for d in days]
    return frame, origins


def preprocess(source, output, months):
    source, output = Path(source), Path(output)
    manifest = pd.read_csv(source/"manifest.csv", dtype=str).set_index("month")
    if not manifest.index.is_unique or not set(months).issubset(manifest.index):
        raise ValueError("Incomplete or duplicate monthly inventory")
    frames, reports = [], []
    for month in months:
        row = manifest.loc[month]
        path = source/"raw"/f"{month}-capitalbikeshare-tripdata.zip"
        if sha256(path.read_bytes()).hexdigest() != row.sha256:
            raise ValueError(f"Checksum mismatch for {month}")
        series, report = aggregate_month(path, month)
        frames.append(series)
        reports.append(report)
        if len(frames) % 10 == 0:
            print(f"Aggregated {len(frames)}/{len(months)} months", flush=True)
    hourly, origins = prepare(pd.concat(frames))
    audit = pd.DataFrame(reports)
    output.mkdir(parents=True, exist_ok=True)
    audit.to_csv(output/"monthly_audit.csv", index=False)
    hourly.to_parquet(output/"hourly.parquet")
    origins.to_parquet(output/"origins.parquet")
    hourly.loc[~hourly.observed, ["quality","raw_count"]].to_csv(output/"flagged_hours.csv")
    return hourly, origins, audit
