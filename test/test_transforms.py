import unittest

import numpy as np

from pyBlindOpt.transforms import KumaraswamyTransform

BOUNDS = np.array([[-5.0, 5.0], [0.0, 1e6], [2.0, 2.0], [-1.0, 1.0]])


def _elites(k, seed=0):
    t = np.random.default_rng(seed).beta(2.0, 5.0, (k, 4))
    return BOUNDS[:, 0] + t * (BOUNDS[:, 1] - BOUNDS[:, 0])


class TestKumaraswamyTransform(unittest.TestCase):
    def test_round_trip_and_ranges(self):
        for k in (1, 2, 3, 8, 30, 200):
            with self.subTest(k=k):
                tf = KumaraswamyTransform().fit(_elites(k), BOUNDS)
                u = np.random.default_rng(1).uniform(0.02, 0.98, (200, 4)) * tf.latent_box[:, 1]
                x = tf.decode(u)
                self.assertTrue(np.all((x >= tf.box[:, 0]) & (x <= tf.box[:, 1] + 1e-9)))
                np.testing.assert_allclose(tf.encode(x), u, atol=1e-6)
                self.assertTrue(np.all(x[:, 2] == 2.0))

    def test_corners_map_to_the_elite_box(self):
        elites = _elites(20)
        tf = KumaraswamyTransform().fit(elites, BOUNDS)
        np.testing.assert_allclose(tf.decode(np.zeros((1, 4)))[0], elites.min(axis=0))
        np.testing.assert_allclose(tf.decode(np.ones((1, 4)))[0], elites.max(axis=0))

    def test_encode_is_monotone(self):
        tf = KumaraswamyTransform().fit(_elites(20), BOUNDS)
        x = tf.box[:, 0] + np.linspace(0, 1, 100)[:, None] * (tf.box[:, 1] - tf.box[:, 0])
        self.assertTrue(np.all(np.diff(tf.encode(x)[:, [0, 1, 3]], axis=0) > 0))

    def test_follows_the_elite_density(self):
        elites = _elites(400)
        tf = KumaraswamyTransform().fit(elites, BOUNDS)
        placed = tf.decode(np.random.default_rng(2).uniform(size=(4000, 4)))
        uniform_mean = tf.box.mean(axis=1)
        for d in (0, 1, 3):
            width = tf.box[d, 1] - tf.box[d, 0]
            self.assertLess(abs(np.median(placed[:, d]) - np.median(elites[:, d])) / width, 0.05)
            self.assertLess(np.median(placed[:, d]), uniform_mean[d])

    def test_few_elites_use_the_one_parameter_warp(self):
        np.testing.assert_allclose(KumaraswamyTransform().fit(_elites(2), BOUNDS).b, 1.0)
        self.assertFalse(np.allclose(KumaraswamyTransform().fit(_elites(60), BOUNDS).b, 1.0))

    def test_identical_elites_open_the_whole_box(self):
        tf = KumaraswamyTransform().fit(np.tile([1.0, 5.0, 2.0, 0.0], (5, 1)), BOUNDS)
        np.testing.assert_array_equal(tf.box, BOUNDS)
        self.assertTrue(np.all(np.isfinite(tf.decode(np.full((3, 4), 0.5)))))

    def test_rejects_bad_k_full(self):
        with self.assertRaises(ValueError):
            KumaraswamyTransform(k_full=2.0)


if __name__ == "__main__":
    unittest.main()
