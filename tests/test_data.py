import tempfile
import unittest
from zipfile import ZipFile
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from src.collect import collect, MONTHS
from src.preprocess import aggregate_month, prepare, preprocess


class DataTests(unittest.TestCase):
    def test_modern_schema(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"demo.zip"
            with ZipFile(path, "w") as z:
                z.writestr("rides.csv", "ride_id,started_at\na,2024-02-01 00:10:00.123\n"
                           "a,2024-02-01 00:10:00.123\nb,invalid\nc,2024-03-01\n")
            counts, stats = aggregate_month(path, "202402")
            self.assertEqual(len(counts), 696)
            self.assertEqual([stats[k] for k in ("duplicates","invalid","outside","retained")],
                             [1,1,1,1])

    def test_history(self):
        idx = pd.date_range("2024-03-01", periods=744, freq="h")
        raw = pd.Series(5,index=idx)
        raw.iloc[400] = 0
        h, o = prepare(raw)
        self.assertFalse(o.loc["2024-03-10","complete_target"])
        self.assertFalse(o.eligible.iloc[:14].any())
        self.assertTrue(o.eligible.iloc[14])
        self.assertTrue(pd.isna(h["count"].iloc[400]))
        self.assertEqual(h.history_count.iloc[400], 5)
        raw.iloc[401:] = 9999
        self.assertTrue(h.iloc[:401].equals(prepare(raw)[0].iloc[:401]))

    def test_full_calendar(self):
        raw = pd.Series(2,index=pd.date_range("2018-01-01","2026-11-30 23:00",freq="h"))
        h, o = prepare(raw)
        self.assertEqual((len(MONTHS),len(h),len(o)), (107,78144,3256))
        self.assertEqual((h.quality == "clock_change").sum(), 18)
        self.assertEqual(o.eligible.sum(), 3256-14-18)

    def test_legacy_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"raw").mkdir()
            name = "201801-capitalbikeshare-tripdata.zip"
            path = root/"raw"/name
            with ZipFile(path, "w") as z:
                z.writestr("rides.csv", "Start date\n2018-01-01 01:00\n2018-01-01 01:00\n")
            row = dict(month="201801",name=name,size=path.stat().st_size,etag="abc")
            with patch("src.collect.inventory",return_value=[row]):
                collect(root, ["201801"])
            h, _, _ = preprocess(root,root/"processed",["201801"])
            self.assertEqual(h.raw_count.iloc[1],2)
            self.assertTrue(pd.read_parquet(root/"processed/hourly.parquet").equals(h))
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                preprocess(root,root/"processed",["201801"])
