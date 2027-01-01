import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import daily


class Dashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        text = (daily.ROOT/"dashboard/forecasts.js").read_text(encoding="utf-8")
        cls.data = json.loads(text.strip().removeprefix("const DATA=").removesuffix(";"))

    def test_replay_and_cost(self):
        d = self.data
        self.assertEqual(len(set(d["dates"])),695)
        self.assertEqual(len(d["names"]),12)
        self.assertEqual(len(d["series"]["actual"]),16680)
        for row in d["metrics"]:
            if row["period"]!="pooled":
                continue
            e = np.subtract(d["series"]["actual"],d["series"][row["model"]])
            self.assertAlmostEqual(abs(e).mean(),row["MAE"],delta=.0051)
            self.assertAlmostEqual(np.where(e>0,30*e,-10*e).mean(),row["cost"],delta=.16)
        self.assertTrue(all(len(s)==16680 for s in d["series"].values()))

    def test_calibration(self):
        s = self.data["series"]
        for r in self.data["intervals"]:
            if r["period"]!="pooled":
                continue
            name = r["model"]
            q = np.array(s[name+"_adjustment"]) if r["method"]=="cal" else 0
            low = np.maximum(0,np.array(s[name+"_p10"])-q)
            high = np.array(s[name+"_p90"])+q
            actual = np.array(s["actual"])
            self.assertAlmostEqual((high-low).mean(),r["width"],delta=.03)
            self.assertAlmostEqual(100*((low<=actual)&(actual<=high)).mean(),r["coverage_pct"],delta=.08)

    def test_live_forecast_and_missing_hour(self):
        d = date(2027,1,2)
        h = dict(time=[f"{d}T{i:02}:00" for i in range(24)],temperature_2m=[7]*24,precipitation=[0]*24)
        pred = daily.forecast(self.data,d,dict(hourly=h))
        self.assertEqual(len(pred),24)
        self.assertGreaterEqual(min(pred),0)
        h["time"].pop()
        with self.assertRaises(ValueError):
            daily.forecast(self.data,d,dict(hourly=h))

    def test_delayed_scoring(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(daily,"LOG",Path(tmp)):
            (daily.LOG/"2025-01-01.json").write_text(json.dumps({"values":[10]*24,"availability":{"available":9000}}))
            pd.DataFrame({"actual":[13]*24},index=pd.date_range("2025-01-01",periods=24,freq="h")).to_csv(daily.LOG/"202501.csv")
            daily.reconcile()
            self.assertTrue(pd.read_csv(daily.LOG/"2025-01-01.csv").error.eq(3).all())

    def test_summary_keeps_latest_forecast_and_last_scored_day_separate(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(daily,"LOG",Path(tmp)):
            for day in ("2025-01-01","2025-02-01"):
                (daily.LOG/f"{day}.json").write_text(json.dumps(dict(
                    day=day,issued="2024-12-31T21:00:00-05:00",values=[10]*24,availability=None)))
            daily.publish_summary()
            feed = daily.LOG/"latest.json"
            self.assertIsNone(json.loads(feed.read_text())["scored"])
            frame = pd.DataFrame(dict(actual=[13]*24,forecast=[10]*24,error=[3]*24),
                                 index=pd.date_range("2025-01-01",periods=24,freq="h"))
            frame.to_csv(daily.LOG/"2025-01-01.csv")
            daily.publish_summary()
            data = json.loads(feed.read_text())
            self.assertEqual(data["day"],"2025-02-01")
            self.assertEqual(data["scored"]["day"],"2025-01-01")
            self.assertEqual(sum(data["scored"]["actual"]),312)
            frame.iloc[:-1].to_csv(daily.LOG/"2025-01-01.csv")
            with self.assertRaises(ValueError):
                daily.publish_summary()

