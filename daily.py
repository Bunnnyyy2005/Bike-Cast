"""DC day-ahead forecast and delayed scoring. Run daily.py from any directory."""
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import json
import logging
import math

import numpy as np
import pandas as pd
import requests
from src.collect import BUCKET
from src.preprocess import aggregate_month

ROOT = Path(__file__).resolve().parent
DC = ZoneInfo("America/New_York")
ARCHIVE = "https://previous-runs-api.open-meteo.com/v1/forecast?latitude=38.9072&longitude=-77.0369&hourly=temperature_2m_previous_day2,precipitation_previous_day2&models=gfs_global&start_date=2024-01-01&end_date=2026-12-01&timezone=UTC"
WEATHER = "https://api.open-meteo.com/v1/forecast?latitude=38.9072&longitude=-77.0369&hourly=temperature_2m,precipitation&timezone=America%2FNew_York&forecast_days=3&models=gfs_global"
BIKES = "https://gbfs.lyft.com/gbfs/2.3/dca-cabi/en/station_status.json"
LOG = ROOT/"data/daily"


def fetch(url):
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return r.json()


def weather_model(counts):
    cache = ROOT/"reports/kaggle-07/weather.parquet"
    if not cache.exists():
        cache.parent.mkdir(parents=True,exist_ok=True)
        w = pd.DataFrame(fetch(ARCHIVE)["hourly"])
        w.index = pd.to_datetime(w.pop("time"), utc=True).dt.tz_convert(DC).dt.tz_localize(None)
        w.groupby(level=0).mean().to_parquet(cache)
    w = pd.read_parquet(cache).join(counts.rename("actual"),how="inner").dropna()
    w.columns = ["temp","rain","actual"]
    # Estimate within-month weather effects after removing day-of-week and hour means.
    t = w.index
    w["wet"] = np.log1p(w.rain)
    w["hot"] = (w.temp-27).clip(lower=0)
    cols = ["temp","hot","wet"]
    group = [t.year,t.month,t.weekday,t.hour]
    means = w.groupby(group)[cols+["actual"]].transform("mean")
    x = (w[cols]-means[cols]).to_numpy()
    y = (w.actual-means.actual)/means.actual.clip(lower=50)
    coeff = np.linalg.solve(x.T@x+np.eye(3)*50,x.T@y)
    normals = w.groupby([t.month,t.hour])[cols].mean().to_numpy()
    assert normals.shape==(288,3)
    return dict(coeff=coeff.tolist(),normals=normals.tolist(),weather=WEATHER,bikes=BIKES)


def forecast(data, day, feed):
    local = pd.date_range(str(day), periods=24, freq="h")
    if local.tz_localize(DC, ambiguous="NaT", nonexistent="NaT").isna().any():
        raise ValueError("Clock change day excluded")
    n = (day-datetime(2027,1,1).date()).days
    if not 0<=n<len(data["days"]):
        raise ValueError("Rebuild calendar projections for this date")
    hours = feed["hourly"]
    rows = [i for i,t in enumerate(hours["time"]) if t.startswith(day.isoformat()+"T")]
    if [hours["time"][i][-5:] for i in rows]!=[f"{h:02d}:00" for h in range(24)]:
        raise ValueError("Missing or irregular DC day")
    model = data["live"]
    values = []
    for h,i in enumerate(rows):
        temp, rain = hours["temperature_2m"][i], hours["precipitation"][i]
        if not all(math.isfinite(x) for x in (temp,rain)) or rain<0:
            raise ValueError("Missing weather")
        weather = [temp,max(0,temp-27),math.log1p(rain)]
        normal = model["normals"][(day.month-1)*24+h]
        factor = 1+sum((x-y)*b for x,y,b in zip(weather,normal,model["coeff"]))
        values.append(math.floor(data["days"][n][h]*min(1.5,max(.2,factor))+.5))
    return values


def reconcile():
    for path in sorted(LOG.glob("????-??-??.json")):
        if path.with_suffix(".csv").exists():
            continue
        day = pd.Timestamp(path.stem)
        month = day.strftime("%Y%m")
        if month>=datetime.now(DC).strftime("%Y%m"):
            continue
        cache = LOG/(month+".csv")
        if not cache.exists():
            file = month+"-capitalbikeshare-tripdata.zip"
            r = requests.get(BUCKET+file,timeout=120)
            if r.status_code in (403,404):
                logging.info("Awaiting archive %s",month)
                return
            r.raise_for_status()
            tmp = LOG/(file+".part")
            tmp.write_bytes(r.content)
            counts,_ = aggregate_month(tmp,month)
            counts.to_frame("actual").to_csv(cache)
            tmp.unlink()
        frame = pd.read_csv(cache,index_col=0,parse_dates=True).loc[path.stem].copy()
        if len(frame)!=24 or frame.actual.eq(0).any():
            logging.warning("Incomplete labels for %s",day)
            continue
        frame["forecast"] = json.loads(path.read_text())["values"]
        frame["error"] = frame.actual-frame.forecast
        frame["absolute_error"] = frame.error.abs()
        temp = path.with_suffix(".csv.part")
        frame.to_csv(temp)
        temp.replace(path.with_suffix(".csv"))
        logging.info("%s MAE %.2f",day,frame.absolute_error.mean())


def publish_summary():
    """Expose one small public record, including only verified scoring rows."""
    records = sorted(LOG.glob("????-??-??.json"))
    if not records:
        return
    latest = json.loads(records[-1].read_text())
    summary = {k: latest[k] for k in ("day", "issued", "values", "availability")}
    summary["scored"] = None
    for path in reversed(records):
        csv = path.with_suffix(".csv")
        if not csv.exists():
            continue
        frame = pd.read_csv(csv, index_col=0, parse_dates=True)
        prediction = json.loads(path.read_text())
        if (not frame.index.equals(pd.date_range(path.stem, periods=24, freq="h"))
                or frame.forecast.tolist() != prediction["values"]
                or not frame.actual.gt(0).all()
                or not frame.error.eq(frame.actual-frame.forecast).all()):
            raise ValueError(f"Inconsistent scores for {path.stem}")
        summary["scored"] = dict(day=path.stem, actual=frame.actual.tolist(),
                                 values=frame.forecast.tolist())
        break
    tmp = LOG/"latest.part"
    tmp.write_text(json.dumps(summary, allow_nan=False))
    tmp.replace(LOG/"latest.json")


def run():
    now = datetime.now(DC)
    day = now.date()+timedelta(days=1)
    dest = LOG/(day.isoformat()+".json")
    clock = pd.date_range(str(day),periods=24,freq="h").tz_localize(DC,ambiguous="NaT",nonexistent="NaT")
    if clock.isna().any():
        logging.info("Skipping clock change on %s",day)
    elif dest.exists():
        logging.info("Keeping first forecast for %s",day)
    else:
        data = json.loads((ROOT/"dashboard/forecasts.js").read_text(encoding="utf-8").strip().removeprefix("const DATA=").removesuffix(";"))
        feed = fetch(WEATHER)
        values = forecast(data,day,feed)
        try:
            gbfs = fetch(BIKES)
            proxy = dict(timestamp=gbfs["last_updated"],available=sum(s["num_bikes_available"] for s in gbfs["data"]["stations"]))
        except Exception:
            logging.exception("Availability snapshot unavailable")
            proxy = None
        issued = datetime.now(DC)
        if issued.date()>=day:
            raise ValueError("Forecast cutoff passed")
        record = dict(issued=issued.isoformat(),day=str(day),values=values,availability=proxy,weather=feed)
        temp = dest.with_suffix(".part")
        temp.write_text(json.dumps(record))
        temp.replace(dest)
        print(day,sum(values),proxy)
        logging.info("Saved %s, %s projected starts",day,sum(values))
    try:
        reconcile()
    finally:
        publish_summary()


if __name__=="__main__":
    LOG.mkdir(exist_ok=True,parents=True)
    logging.basicConfig(filename=LOG/"job.log",level=logging.INFO,format="%(asctime)s %(message)s")
    try:
        run()
    except Exception:
        logging.exception("Daily job failed")
        raise

