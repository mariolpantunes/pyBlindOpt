"""Tests for the packaging metadata.

The version reported by `pyBlindOpt.__version__` once drifted from the one the
distribution publishes (0.3.0 shipped reporting 0.2.0). That breaks nothing,
so nothing surfaces it without being asserted.
"""

import os
import tomllib
import unittest

import pyBlindOpt

ROOT = os.path.join(os.path.dirname(__file__), os.pardir)


class TestPackaging(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(ROOT, "pyproject.toml"), "rb") as handle:
            self.project = tomllib.load(handle)["project"]

    def test_reported_version_matches_the_published_one(self):
        self.assertEqual(pyBlindOpt.__version__, self.project["version"])

    def test_contact_address_is_the_one_pyproject_publishes(self):
        self.assertEqual(pyBlindOpt.__email__, self.project["authors"][0]["email"])


if __name__ == "__main__":
    unittest.main()
