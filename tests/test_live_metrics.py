import csv
import time
import unittest

import numpy as np

from modules.live_metrics import GpuPoller, LiveMetrics, SimilaritySampler, cosine


class LiveMetricsTest(unittest.TestCase):
    def test_percentiles_and_fps(self):
        m = LiveMetrics()
        for i in range(101):
            m.record_frame(float(i), timestamp=i * 0.1)  # 10 fps, latency 0..100
        s = m.snapshot()
        self.assertAlmostEqual(s["fps"], 10.0)
        self.assertAlmostEqual(s["p50"], 50.0)
        self.assertAlmostEqual(s["p95"], 95.0)

    def test_window_eviction(self):
        m = LiveMetrics(window=5)
        for i in range(20):
            m.record_frame(1.0, timestamp=i)
        self.assertEqual(m.snapshot()["frames"], 5)

    def test_similarity_none_handling(self):
        m = LiveMetrics()
        self.assertIsNone(m.snapshot()["sim_mean"])
        r1, r2, r3 = (m.record_frame(1.0, timestamp=t) for t in (0, 1, 2))
        m.set_similarity(r1, 0.5)
        m.set_similarity(r2, None)
        m.set_similarity(r3, 0.7)
        s = m.snapshot()
        self.assertAlmostEqual(s["sim_mean"], 0.6)
        self.assertEqual(s["sim_last"], 0.7)

    def test_csv_columns(self):
        m = LiveMetrics()
        r = m.record_frame(12.5, timestamp=1.0)
        m.record_frame(14.0, timestamp=1.5)
        m.set_similarity(r, 0.8)
        path = self._tmp()
        self.assertEqual(m.export_csv(path), 2)
        rows = list(csv.reader(open(path)))
        self.assertEqual(rows[0], ["timestamp", "latency_ms", "fps", "id_similarity"])
        self.assertEqual(rows[1][2:], ["", "0.8000"])
        self.assertEqual(rows[2][2:], ["2.00", ""])

    def _tmp(self):
        import tempfile, os
        fd, p = tempfile.mkstemp(suffix=".csv")
        os.close(fd)
        self.addCleanup(os.remove, p)
        return p

    def test_sampler_every_n_and_drop_when_busy(self):
        m = LiveMetrics()
        face = type("F", (), {"normed_embedding": np.array([1.0, 0.0])})()
        s = SimilaritySampler(m, analyse=lambda f: face, every_n=3)
        src = np.array([1.0, 0.0])
        rows = [m.record_frame(1.0, timestamp=i) for i in range(3)]
        sent = [s.maybe_submit(np.zeros((2, 2, 3)), r, src) for r in rows]
        self.assertEqual(sent, [False, False, True])
        for _ in range(50):
            if rows[2][2] is not None:
                break
            time.sleep(0.02)
        self.assertAlmostEqual(rows[2][2], 1.0)
        s.close()

    def test_cosine_and_parse(self):
        self.assertAlmostEqual(cosine([1, 0], [0, 1]), 0.0)
        self.assertIsNone(cosine([0, 0], [1, 1]))
        self.assertEqual(GpuPoller.parse("37, 1024, 8192\n"), (37.0, 1024.0, 8192.0))


if __name__ == "__main__":
    unittest.main()
