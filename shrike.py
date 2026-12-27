#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from shrike_tasks.config import load_config, mapping_to_argv
from shrike_tasks.device import benchmark_serial
from shrike_tasks.release import package_release, validate_release_manifest


RECIPES = {
    "butterfly-tinystories-12m": "models/butterfly-tinystories-12m/recipe.yaml",
    "butterfly-simplewiki-12m": "models/butterfly-simplewiki-12m/recipe.yaml",
    "bumblebee-kws": "models/bumblebee-kws/recipe.yaml",
    "bumblebee-person": "models/bumblebee-person/recipe.yaml",
}


def default_config(recipe: str) -> dict[str, Any]:
    try:
        path = Path(__file__).resolve().parent / RECIPES[recipe]
    except KeyError as exc:
        raise ValueError(f"Unknown recipe {recipe!r}; choose from {', '.join(RECIPES)}") from exc
    return load_config(path)


def invoke_lm(command: str, section: dict[str, Any]) -> None:
    import train_shrike_lm

    argv = [command, *mapping_to_argv(section)]
    args = train_shrike_lm.build_parser().parse_args(argv)
    args.func(args)


def command_prepare(args: argparse.Namespace) -> None:
    config = load_config(args.config) if args.config else default_config(args.recipe)
    if args.work_dir:
        config.setdefault("prepare", {})["work_dir"] = args.work_dir
    if config["recipe"] == "butterfly-tinystories-12m":
        invoke_lm("prepare", config.get("prepare", {}))
    elif config["recipe"] == "butterfly-simplewiki-12m":
        from shrike_tasks import wiki

        wiki.prepare(config)
    elif config["recipe"] == "bumblebee-kws":
        from shrike_tasks import kws

        kws.prepare(config)
    elif config["recipe"] == "bumblebee-person":
        from shrike_tasks import vision

        vision.prepare(config)
    else:
        raise ValueError(f"Unsupported recipe: {config['recipe']}")


def command_train(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if config["recipe"].startswith("butterfly-"):
        invoke_lm("train", config.get("train", {}))
    elif config["recipe"] == "bumblebee-kws":
        from shrike_tasks import kws

        kws.train(config)
    elif config["recipe"] == "bumblebee-person":
        from shrike_tasks import vision

        vision.train(config)
    else:
        raise ValueError(f"Unsupported recipe: {config['recipe']}")


def command_evaluate(args: argparse.Namespace) -> None:
    config = load_config(args.config) if args.config else None
    recipe = config["recipe"] if config else args.recipe
    if recipe.startswith("butterfly-"):
        values = dict((config or default_config(recipe)).get("evaluate", {}))
        values["checkpoint"] = args.checkpoint
        invoke_lm("quant-check", values)
    elif recipe == "bumblebee-kws":
        from shrike_tasks import kws

        kws.evaluate(config or default_config(recipe), Path(args.checkpoint))
    elif recipe == "bumblebee-person":
        from shrike_tasks import vision

        vision.evaluate(config or default_config(recipe), Path(args.checkpoint))
    else:
        raise ValueError("Supply --config or a supported --recipe")


def command_export(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.target == "shrike-lm":
        if not config["recipe"].startswith("butterfly-"):
            raise ValueError("shrike-lm target requires a Butterfly config")
        import export_shrike_model

        values = dict(config.get("export", {}))
        if args.checkpoint:
            values["checkpoint"] = args.checkpoint
        parser = export_shrike_model.build_parser()
        parsed = parser.parse_args(mapping_to_argv(values))
        export_shrike_model.export(parsed)
    elif args.target == "esp32s3-espdl":
        if config["recipe"] == "bumblebee-kws":
            from shrike_tasks import kws

            kws.export_espdl(config, Path(args.checkpoint) if args.checkpoint else None)
        elif config["recipe"] == "bumblebee-person":
            from shrike_tasks import vision

            vision.export_espdl(config, Path(args.checkpoint) if args.checkpoint else None)
        else:
            raise ValueError("esp32s3-espdl target requires a Bumblebee recipe")
    else:
        raise ValueError(f"Unknown target: {args.target}")


def command_package(args: argparse.Namespace) -> None:
    manifest = package_release(load_config(args.config), args.output_dir)
    errors = validate_release_manifest(manifest)
    if errors:
        raise RuntimeError("Invalid packaged release: " + "; ".join(errors))
    print(manifest)


def command_validate(args: argparse.Namespace) -> None:
    errors = validate_release_manifest(args.manifest)
    if errors:
        raise RuntimeError("; ".join(errors))
    print("release manifest valid")


def command_benchmark(args: argparse.Namespace) -> None:
    result = benchmark_serial(args.device, args.baud, args.timeout, args.output)
    print(json.dumps(result, indent=2))


def command_encode_prompt(args: argparse.Namespace) -> None:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(args.tokenizer)
    bos = tokenizer.token_to_id("<bos>")
    if bos is None:
        raise RuntimeError("Tokenizer has no <bos> token")
    ids = [bos, *tokenizer.encode(args.prompt, add_special_tokens=False).ids]
    print("p " + " ".join(str(value) for value in ids))


def command_console(args: argparse.Namespace) -> None:
    try:
        from shrike_tasks.console import run_console

        run_console(args)
    except ImportError as exc:
        raise SystemExit("Install requirements-console.txt to use the USB console.") from exc
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Shrike-Fi: {exc}") from exc
    except (KeyboardInterrupt, EOFError):
        print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and release Shrike model recipes")
    commands = parser.add_subparsers(dest="command", required=True)

    recipes = commands.add_parser("recipes", help="List built-in recipes")
    recipes.set_defaults(func=lambda _args: print("\n".join(RECIPES)))

    prepare = commands.add_parser("prepare")
    prepare.add_argument("--recipe", choices=RECIPES)
    prepare.add_argument("--config", default="")
    prepare.add_argument("--work-dir", default="")
    prepare.set_defaults(func=command_prepare)

    train = commands.add_parser("train")
    train.add_argument("--config", required=True)
    train.set_defaults(func=command_train)

    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--config", default="")
    evaluate.add_argument("--recipe", choices=RECIPES, default="")
    evaluate.set_defaults(func=command_evaluate)

    export = commands.add_parser("export")
    export.add_argument("--target", choices=("shrike-lm", "esp32s3-espdl"), required=True)
    export.add_argument("--config", required=True)
    export.add_argument("--checkpoint", default="")
    export.set_defaults(func=command_export)

    package = commands.add_parser("package")
    package.add_argument("--config", required=True)
    package.add_argument("--output-dir", default="")
    package.set_defaults(func=command_package)

    validate = commands.add_parser("validate-release")
    validate.add_argument("--manifest", required=True)
    validate.set_defaults(func=command_validate)

    console = commands.add_parser("console", help="Type a prompt and stream text from Shrike-Fi over USB")
    console.add_argument("--device", help="USB serial port, e.g. /dev/ttyACM0 or COM5")
    console.add_argument("--model", choices=("tinystories", "simplewiki"), default="tinystories")
    console.add_argument("--prompt", help="Generate once and exit instead of prompting repeatedly")
    console.add_argument("--max-new-tokens", type=int, default=24)
    console.add_argument("--flash", action="store_true", help="Install firmware and model on --device first")
    console.set_defaults(func=command_console)

    benchmark = commands.add_parser("benchmark")
    benchmark.add_argument("--device", required=True)
    benchmark.add_argument("--baud", type=int, default=115200)
    benchmark.add_argument("--timeout", type=float, default=120.0)
    benchmark.add_argument("--output", default="")
    benchmark.set_defaults(func=command_benchmark)

    prompt = commands.add_parser("encode-prompt")
    prompt.add_argument("--tokenizer", default="models/butterfly-tinystories-12m/data/tokenizer.json")
    prompt.add_argument("--prompt", required=True)
    prompt.set_defaults(func=command_encode_prompt)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "prepare" and not args.recipe and not args.config:
        raise SystemExit("prepare requires --recipe or --config")
    args.func(args)


if __name__ == "__main__":
    main()
