import unittest

import numpy as np

import pyBlindOpt.init as init
from pyBlindOpt.callback import StagnationExploration
from pyBlindOpt.solutions import SolutionTracker
from pyBlindOpt.transforms import (
    IdentityTransform,
    KumaraswamyTransform,
    MarginalTransform,
    Transform,
)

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


class _Power(MarginalTransform):
    """The example of the README."""

    def _fit_unit(self, t, w):
        self.a = np.log(0.5) / np.log(np.clip(w @ t, 0.15, 0.85))

    def _forward(self, t):
        return t**self.a

    def _inverse(self, u):
        return u ** (1.0 / self.a)


class _Rotation(Transform):
    """Not axis aligned: its region is a rotated box around the elites."""

    def _fit(self, elites):
        self.mean = elites.mean(axis=0)
        self.scale = np.where(self.free, self.bounds[:, 1] - self.bounds[:, 0], 1.0)
        self.q = np.linalg.qr(np.random.default_rng(0).normal(size=(len(self.mean),) * 2))[0]
        u = self.encode(elites)
        self.latent_box = np.column_stack((u.min(axis=0), u.max(axis=0)))

    def encode(self, x):
        return (x - self.mean) / self.scale @ self.q

    def decode(self, u):
        return np.where(self.free, u @ self.q.T * self.scale + self.mean, self.bounds[:, 0])

    def contains(self, x):
        u = self.encode(x)
        return np.all((u > self.latent_box[:, 0]) & (u < self.latent_box[:, 1]), axis=1)


class TestExtension(unittest.TestCase):
    """Any subclass works wherever a transform is accepted."""

    transforms = (IdentityTransform, KumaraswamyTransform, _Power, _Rotation)

    def test_base_classes_are_abstract(self):
        for cls in (Transform, MarginalTransform):
            with self.assertRaises(TypeError):
                cls()  # type: ignore[abstract]

    def test_round_trip(self):
        elites = _elites(20)
        for cls in self.transforms:
            with self.subTest(transform=cls.__name__):
                tf = cls()
                self.assertIs(tf.fit(elites, BOUNDS), tf)
                np.testing.assert_allclose(tf.decode(tf.encode(elites)), elites, rtol=1e-6)

    def test_identity_is_even(self):
        tf = IdentityTransform().fit(_elites(20), BOUNDS)
        np.testing.assert_allclose(tf.decode(np.full((1, 4), 0.5))[0], tf.box.mean(axis=1))

    def test_oblesa_and_exploration_accept_every_transform(self):
        def objective(x):
            return np.sum(((x - BOUNDS[:, 0]) / [10.0, 1e6, 1.0, 2.0] - 0.3) ** 2, axis=1)

        for cls in self.transforms:
            with self.subTest(transform=cls.__name__):
                tracker = SolutionTracker(BOUNDS, seed=0)
                pop = init.oblesa(objective, BOUNDS, n_pop=16, seed=3, rounds=2,
                                  transform=cls(), solutions=tracker)
                explore = StagnationExploration(objective, BOUNDS, solutions=tracker, transform=cls(),
                                        trigger=lambda *_: True, exploit_fraction=1.0, seed=1)
                self.assertIsInstance(explore.transform, cls)
                result = explore(0, objective(pop), pop)
                assert result is not None and result.population is not None
                for x in (pop, tracker.positions, result.population):
                    self.assertTrue(np.all((x >= BOUNDS[:, 0]) & (x <= BOUNDS[:, 1])))

    def test_few_points_in_the_region_fall_back_to_the_elites(self):
        class Empty(IdentityTransform):
            def contains(self, x):
                return np.zeros(len(x), dtype=bool)

        x, seen = _elites(12), []

        def place(points, scores, box):
            seen.append(scores)
            return points[:3]

        init._probe_region(Empty(), x, np.arange(12.0), np.arange(5), BOUNDS, place)
        np.testing.assert_array_equal(seen[0], np.arange(5.0))


class TestOblesaTransform(unittest.TestCase):
    def _run(self, **kwargs):
        calls = []

        def objective(x):
            calls.append(np.array(x))
            unit = (x - BOUNDS[:, 0]) / np.where(BOUNDS[:, 1] > BOUNDS[:, 0], BOUNDS[:, 1] - BOUNDS[:, 0], 1.0)
            return np.sum((unit[:, [0, 1, 3]] - 0.3) ** 2, axis=1)

        pop = init.oblesa(objective, BOUNDS, n_pop=16, seed=3, **kwargs)
        return calls, pop, objective

    def test_probes_stay_in_the_elite_box_and_batches_in_n_pop(self):
        calls, pop, objective = self._run(scope="local", transform=KumaraswamyTransform())
        self.assertEqual([len(x) for x in calls], [16] * 3)
        pool = np.vstack(calls[:2])
        elites = pool[np.argsort(objective(pool), kind="stable")[:4]]
        self.assertTrue(np.all((calls[2] >= elites.min(axis=0)) & (calls[2] <= elites.max(axis=0))))
        self.assertTrue(np.all(pop[:, 2] == 2.0))

    def test_only_local_stages_are_warped(self):
        plain, _, _ = self._run(scope="dual")
        warped, _, _ = self._run(scope="dual", transform=KumaraswamyTransform())
        self.assertEqual(len(warped), 4)
        np.testing.assert_array_equal(plain[1], warped[1])
        self.assertFalse(np.array_equal(plain[2], warped[2]))
        # The global stage still probes outside the box of the local one.
        self.assertTrue(np.any(warped[3] < warped[2].min(axis=0)))

    def test_accepts_the_uniform_null_and_several_rounds(self):
        calls, _, _ = self._run(scope="local", rounds=3, transform=KumaraswamyTransform(),
                                engine=init.uniform_engine)
        self.assertEqual(len(calls), 5)

    def test_rejects_options_it_cannot_honour(self):
        with self.assertRaisesRegex(ValueError, "elite box"):
            self._run(scope="global", transform=KumaraswamyTransform())
        with self.assertRaisesRegex(ValueError, "elite box"):
            self._run(envelope_pad=0.1, transform=KumaraswamyTransform())


if __name__ == "__main__":
    unittest.main()
