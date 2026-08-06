from __future__ import annotations

import contextlib
import io
import unittest

import shrike


class CliTests(unittest.TestCase):
    def test_recipe_listing(self) -> None:
        args = shrike.build_parser().parse_args(["recipes"])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            args.func(args)
        self.assertIn("butterfly-tinystories-12m", output.getvalue())
        self.assertIn("bumblebee-kws", output.getvalue())


if __name__ == "__main__":
    unittest.main()
