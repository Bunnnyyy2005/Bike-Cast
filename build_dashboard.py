"""Rebuild the offline dashboard data from the processed counts and notebook 06."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from xgboost import XGBRegressor
from daily import weather_model

root = Path(__file__).resolve().parent
reports = root / "reports/kaggle-06-v1"
counts = pd.read_parquet(root / "data/processed/hourly.parquet")["count"].dropna()
holidays = USFederalHolidayCalendar().holidays("2022-01-01", "2028-12-31")


def calendar(index):
    phase = 2 * np.pi * index.dayofyear / 365.25
    return np.column_stack([
        index.hour, index.weekday, index.weekday >= 5, index.normalize().isin(holidays),
        np.sin(phase), np.cos(phase), index.year,
    ])


def project(cutoff, index):
    # Later years share the latest learned trend level. No future demand lags.
    train = counts.loc["2022":cutoff]
    assert train.index.max() < index.min()
    model = XGBRegressor(n_estimators=250, max_depth=6, learning_rate=0.06,
                         tree_method="hist", random_state=42, n_jobs=2)
    model.fit(calendar(train.index), train)
    return np.maximum(0, model.predict(calendar(index))).round().astype(int)


# Replay a long-range forecast from November 2024. Calibrate on 2025 only.
past = counts.loc["2025":"2026-11"]
error = (past - project("2024-11", past.index)).abs()
radius = error.loc["2025"].groupby(lambda t: t.hour).quantile(.8, interpolation="higher")
check = error.loc["2026-01":"2026-11"]
future = pd.date_range("2027-01-01", "2028-12-31 23:00", freq="h")
values = project("2026-11", future)
assert len(values) == 731 * 24 and len(radius) == 24
data = {
    "live": weather_model(counts),
    "days": values.reshape(-1, 24).tolist(),
    "radius": radius.astype(int).tolist(),
    "mae": round(check.mean(), 2),
    "coverage": round(100 * np.mean(check.to_numpy() <= radius.to_numpy()[check.index.hour]), 2),
    "metrics": pd.read_csv(reports / "metrics.csv").to_dict("records"),
    "intervals": pd.read_csv(reports / "intervals.csv").to_dict("records"),
}
def benchmark():
    z = pd.read_parquet(reports / "forecasts.parquet").sort_values(["origin","horizon"]).reset_index(drop=True)
    idx = pd.DatetimeIndex(z.origin + pd.to_timedelta(z.horizon-1, unit="h"))
    assert idx.is_unique and len(idx)==16680
    np.testing.assert_array_equal(z.actual, counts.loc[idx])
    np.testing.assert_array_equal(z.horizon, np.tile(np.arange(1,25),695))
    history = pd.read_parquet(root/"data/processed/hourly.parquet").history_count
    z["Seasonal naive"] = history.loc[idx - pd.Timedelta(hours=168)].to_numpy()
    names = [m["model"] for m in data["metrics"] if m["period"]=="pooled"] + ["Seasonal naive"]
    extra = root/"reports/kaggle-07/chronos2.parquet"
    if extra.exists():
        c = pd.read_parquet(extra).reset_index(drop=True)
        for k in ["origin","horizon","actual","fold"]:
            np.testing.assert_array_equal(c[k],z[k])
        for k in ["C2 calendar","C2 weather","C2 weather LoRA"]:
            z[k] = c[k]
            names.append(k)
    assert np.isfinite(z[names]).all().all()
    rows = []
    for period, part in [("pooled",z),*z.groupby(z.origin.dt.year)]:
        for m in names:
            e = part.actual.to_numpy(float)-part[m].to_numpy(float)
            rows.append(dict(period=str(period),model=m,MAE=abs(e).mean(),RMSE=np.sqrt((e**2).mean()),
                WAPE_pct=100*abs(e).sum()/part.actual.sum(),low=np.maximum(e,0).mean(),
                high=np.maximum(-e,0).mean(),cost=30*np.maximum(e,0).mean()+10*np.maximum(-e,0).mean()))
    for r in data["metrics"]:
        match=next(a for a in rows if a["model"]==r["model"] and a["period"]==str(r["period"]))
        np.testing.assert_allclose([match[k] for k in ("MAE","RMSE","WAPE_pct")],
                                   [r[k] for k in ("MAE","RMSE","WAPE_pct")],rtol=1e-6)
    pd.DataFrame(rows).to_csv(root/"reports/comparison.csv",index=False)
    data.update(metrics=rows,names=names,dates=z.origin.dt.strftime("%Y-%m-%d").unique().tolist(),
                series={k:z[k].to_numpy(float).round(2).tolist() for k in ["actual",*names]})
    for k in names:
        if k+"_adjustment" in z:
            for suffix in ["_p10","_p90","_adjustment"]:
                data["series"][k+suffix]=z[k+suffix].to_numpy(float).round(2).tolist()
    print(pd.DataFrame(rows).query("period=='pooled'").round(2).to_string(index=False))

benchmark()
(root / "dashboard/forecasts.js").write_text(
    "const DATA=" + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";\n",
    encoding="utf-8",
)
print("2026 replay MAE", data["mae"], "coverage", data["coverage"], "peak", values.max())
