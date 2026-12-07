from __future__ import annotations

import contextlib
import io
import unittest
from pathlib import Path

import shrike
from shrike_tasks.config import load_config, resolve_path


class CliTests(unittest.TestCase):
    def test_recipe_listing(self) -> None:
        args = shrike.build_parser().parse_args(["recipes"])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            args.func(args)
        self.assertIn("butterfly-tinystories-12m", output.getvalue())
        self.assertIn("bumblebee-kws", output.getvalue())

    def test_model_configs_resolve_from_the_repository_root(self) -> None:
        root = Path(shrike.__file__).resolve().parent
        for recipe, config_path in shrike.RECIPES.items():
            with self.subTest(recipe=recipe):
                config = shrike.default_config(recipe)
                self.assertEqual(config["recipe"], recipe)
                model_card = config["release"]["artifacts"][0]["source"]
                self.assertEqual(
                    resolve_path(config, model_card),
                    (root / config_path).with_name("README.md"),
                )
                self.assertTrue(resolve_path(config, model_card).is_file())
                legacy_path = root / "configs" / (recipe.replace("-", "_") + ".yaml")
                self.assertEqual(load_config(legacy_path), config)


if __name__ == "__main__":
    unittest.main()
