"""Independently check the Bike-Cast stage-one outputs without fitting a model."""
from pathlib import Path
from hashlib import sha256

import pandas as pd


def validate(source, output, report):
    source, output = Path(source), Path(output)
    manifest = pd.read_csv(source / "manifest.csv", dtype={"month": str})
    audit = pd.read_csv(output / "monthly_audit.csv", dtype={"month": str})
    h = pd.read_parquet(output / "hourly.parquet")
    o = pd.read_parquet(output / "origins.parquet")
    months = pd.period_range("2018-01", "2026-11", freq="M").strftime("%Y%m").tolist()
    assert manifest.month.tolist() == audit.month.tolist() == months
    assert manifest.sha256.is_unique
    for item in manifest.itertuples():
        path = source / "raw" / f"{item.month}-capitalbikeshare-tripdata.zip"
        assert path.stat().st_size == item.size, item.month
        assert sha256(path.read_bytes()).hexdigest() == item.sha256, item.month
    assert (audit.rows == audit[["retained", "outside", "duplicates", "invalid"]].sum(axis=1)).all()
    assert h.index.equals(pd.date_range("2018-01-01", "2026-11-30 23:00", freq="h"))
    assert o.index.equals(h.index[::24])
    assert (h.raw_count >= 0).all()
    assert h.raw_count.groupby(h.index.strftime("%Y%m")).sum().tolist() == audit.retained.tolist()
    assert h.observed.equals(h["count"].notna())
    assert (h.loc[h.observed, "count"] == h.loc[h.observed, "raw_count"]).all()
    assert (h.loc[h.observed, "history_count"] == h.loc[h.observed, "count"]).all()
    assert h.quality.eq("clock_change").sum() == 18
    for t in h.index[~h.observed]:
        prior = h["count"].get(t - pd.Timedelta(days=7))
        if pd.isna(prior):
            prior = h.loc[(h.index < t) & (h.index.hour == t.hour), "count"].median()
        actual = h.at[t, "history_count"]
        assert actual == prior or (pd.isna(prior) and pd.isna(actual)), t
    for i, row in enumerate(o.itertuples()):
        j = i * 24
        assert row.history_start == row.Index - pd.Timedelta(days=14)
        assert row.last_target == row.Index + pd.Timedelta(hours=23)
        valid = j >= 336 and h.history_count.iloc[j-336:j].notna().all()
        full = h["count"].iloc[j:j+24].notna().all()
        assert row.complete_target == full and row.complete_history == valid
        assert row.eligible == (valid and full)
        assert row.split == {2024:"development", 2025:"confirmation", 2026:"test"}.get(row.Index.year, "train")
    lines = ["# Bike-Cast | Data validation", "",
             "All structural checks passed for January 2018 through November 2026.", "",
             f"Verified {len(months)} ZIPs ({manifest['size'].sum():,} bytes) against their collected SHA-256 hashes.",
             "All monthly row totals reconcile. Each eligible date has 336 preceding inputs and 24 observed labels.",
             "", "| Measure | Count |", "|---|---:|"]
    for name in ["rows", "retained", "invalid", "outside", "duplicates"]:
        lines.append(f"| {name} | {audit[name].sum():,} |")
    for name, n in h.quality.value_counts().items():
        lines.append(f"| {name} hours | {n:,} |")
    lines.extend([f"| Total hours | {len(h):,} |", f"| Eligible dates | {o.eligible.sum():,} |",
                  "", "| Split | Dates | Eligible | Excluded |", "|---|---:|---:|---:|"])
    for name, group in o.groupby("split", sort=False):
        lines.append(f"| {name} | {len(group):,} | {group.eligible.sum():,} | {(~group.eligible).sum():,} |")
    lines.extend(["", "## Coverage caveats", "",
                  "A matching checksum confirms file integrity against the collection manifest. It cannot prove provider completeness.",
                  "Out-of-month starts are excluded to avoid overlapping files. Some boundary trips may be lost.",
                  "Legacy files lack ride IDs. Duplicate checks apply within each month when IDs exist.",
                  "Unverified empty hours and clock changes are masked. Excluding dates with missing labels may underrepresent quiet days.",
                  "", "Review monthly_audit.csv and flagged_hours.csv before training."])
    Path(report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:24]))


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    validate(base/"data", base/"data/processed", base/"reports/validation.md")
