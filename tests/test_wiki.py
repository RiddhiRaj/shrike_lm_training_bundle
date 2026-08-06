from __future__ import annotations

import unittest

from shrike_tasks.wiki import split_for


class WikiTests(unittest.TestCase):
    def test_split_is_deterministic(self) -> None:
        self.assertEqual(split_for("123", 2), split_for("123", 2))
        self.assertIn(split_for("456", 2), {"train", "val"})


if __name__ == "__main__":
    unittest.main()
