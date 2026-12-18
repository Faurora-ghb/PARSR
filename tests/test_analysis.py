import csv
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
import numpy as np
from analysis.evaluate import evaluate, read_manifest, summarize, write_csv
from analysis.evaluation_helpers import event_scores, fss, block_mae, radial_power, wet_codebook_statistics
from analysis.radolan_protocol import (
    HR_WINDOW_SIZE,
    LR_WINDOW_SIZE,
    MONTH_SPLITS,
    aggregate_x3,
    classify_window,
    temporal_group,
)
from parsr.terrain import EARTH_RADIUS_KM, terrain_channels, terrain_gradient_magnitude


class ProtocolTests(unittest.TestCase):
    def test_scores_and_undefined(self):
        ref = np.array([[1., 1.], [0., 0.]])
        pred = np.array([[1., 0.], [1., 0.]])
        s = event_scores(ref, pred)
        self.assertEqual((s['tp'], s['fp'], s['fn'], s['tn']), (1, 1, 1, 1))
        self.assertEqual(s['csi'], 1/3)
        self.assertEqual(s['pod'], .5)
        self.assertEqual(s['far'], .5)
        self.assertEqual(s['hss'], 0)
        self.assertTrue(np.isnan(event_scores(np.zeros((2, 2)), np.zeros((2, 2)))['pod']))
        self.assertTrue(np.isnan(fss(np.zeros((3, 3)), np.zeros((3, 3)), k=3)))

    def test_blocks_ignore_invalid_and_remainder(self):
        a = np.zeros((5, 5)); b = a.copy(); b[:2, :2] = 2
        valid = np.ones_like(a, dtype=bool); valid[2, 2] = False
        self.assertAlmostEqual(block_mae(a, b, valid, k=2), 2/3)

    def test_common_support_and_summary(self):
        hr = np.ones((27, 27)); a = hr.copy(); b = hr.copy(); b[0, 0] = np.nan
        groups = {'hour': {'A': (hr, a, np.ones_like(hr, bool)), 'B': (hr, b, np.ones_like(hr, bool))}}
        rows = evaluate(groups)
        self.assertEqual([r['valid_pixels'] for r in rows], [728, 728])
        self.assertEqual([r['rmse'] for r in rows], [0, 0])
        self.assertEqual(summarize(rows)[0]['n_rmse'], 1)

    def test_manifest_rejects_unpaired_methods(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); np.savez(root/'x.npz', hr=np.ones((2, 2)), pred=np.ones((2, 2)))
            (root/'manifest.csv').write_text('sample_id,method,path\na,A,x.npz\na,B,x.npz\nb,A,x.npz\n')
            with self.assertRaisesRegex(ValueError, 'same methods'):
                read_manifest(root/'manifest.csv')

    def test_blank_nan_and_radolan(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'x.csv'; write_csv(p, [{'x': np.nan}])
            with p.open() as f: self.assertEqual(next(csv.DictReader(f))['x'], '')
        lr, valid, expanded = aggregate_x3(np.arange(9).reshape(3, 3), np.ones((3, 3), bool))
        self.assertEqual(lr[0, 0], 4); self.assertTrue(valid[0, 0]); self.assertTrue(expanded.all())
        # Discards incomplete border blocks when shape is not divisible by 3.
        lr_trim, valid_trim, _ = aggregate_x3(np.ones((5, 4)), np.ones((5, 4), bool))
        self.assertEqual(lr_trim.shape, (1, 1)); self.assertTrue(valid_trim[0, 0])
        # Paper Section 5.1: 192x192 HR / 64x64 LR, Jul-Nov 2005-2022, 72/9/9 months (seed 42).
        self.assertEqual((HR_WINDOW_SIZE, LR_WINDOW_SIZE), (192, 64))
        counts = {s: sum(1 for v in MONTH_SPLITS.values() if v == s) for s in ('train', 'val', 'test')}
        self.assertEqual(counts, {'train': 72, 'val': 9, 'test': 9})
        self.assertIsNone(temporal_group(datetime(2022, 6, 15)))
        self.assertIsNone(temporal_group(datetime(2023, 8, 1)))
        self.assertIn(temporal_group(datetime(2022, 8, 1)), {'train', 'val', 'test'})
        self.assertEqual(classify_window(datetime(2022, 8, 1), (0, 192, 0, 192)),
                         (temporal_group(datetime(2022, 8, 1)), 'radklim'))
        self.assertIsNone(classify_window(datetime(2022, 8, 1), (0, 240, 0, 240)))
        self.assertIsNone(classify_window(datetime(2022, 8, 1), (1, 193, 0, 192)))

    def test_terrain_gradient_metric_and_geographic(self):
        # Uniform metric grid: E = 30*y_idx + 40*x_idx -> |grad E| = sqrt((30/dy)^2 + (40/dx)^2) m/km
        y_idx, x_idx = np.mgrid[0:6, 0:6]
        elev = (30.0 * y_idx + 40.0 * x_idx).astype(np.float32)
        s_1km = terrain_gradient_magnitude(elev, dy_km=1.0, dx_km=1.0)
        s_3km = terrain_gradient_magnitude(elev, dy_km=3.0, dx_km=3.0)
        self.assertTrue(np.allclose(s_1km, 50.0, atol=1e-4))
        self.assertTrue(np.allclose(s_3km, 50.0 / 3.0, atol=1e-4))

        # Geographic lat/lon grid: zonal physical distance shrinks by cos(lat) at higher latitude.
        lat = np.array([30.0, 40.0, 50.0, 60.0])
        lon = np.array([-100.0, -99.0, -98.0, -97.0])
        elev_zonal = np.broadcast_to(100.0 * np.arange(4, dtype=np.float32)[None, :], (4, 4))
        s_geo = terrain_gradient_magnitude(elev_zonal, lat=lat, lon=lon)
        expected_dx_km = EARTH_RADIUS_KM * np.cos(np.deg2rad(lat)) * np.deg2rad(1.0)
        expected_slope = 100.0 / expected_dx_km
        self.assertTrue(np.allclose(s_geo[:, 1], expected_slope, rtol=1e-4))
        self.assertGreater(s_geo[-1, 1], s_geo[0, 1])

        ch = terrain_channels(elev_zonal, lat=lat, lon=lon)
        self.assertEqual(ch.shape, (2, 4, 4))
        self.assertTrue(np.isfinite(ch).all())

    def test_spectrum_and_codebook(self):
        _, power = radial_power(np.ones((32, 32)), 1, 1, np.linspace(0, .5, 6))
        self.assertTrue(np.allclose(power[np.isfinite(power)], 0))
        self.assertEqual(wet_codebook_statistics(np.ones(4)), (1, 4))


if __name__ == '__main__':
    unittest.main()
