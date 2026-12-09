"""Launch the standalone TensorFlow worker from the native environment."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


WORKER = Path(__file__).with_name("tf_reference_worker.py").resolve()


def add_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tf-python", type=Path,
                       help="Python interpreter in a TensorFlow-compatible environment")
    group.add_argument("--tf-command", type=shlex.split,
                       help="Runtime command including Python, e.g. 'conda run -n tf python'")


def runtime_command(args: argparse.Namespace) -> list[str]:
    if args.tf_command is not None:
        if not args.tf_command:
            raise ValueError("--tf-command must not be empty")
        return args.tf_command
    return [str(args.tf_python.absolute()) if args.tf_python is not None else sys.executable]

def run_worker(runtime: list[str], action: str, **paths: Path) -> None:
    command = [*runtime, str(WORKER), action]
    for name, path in paths.items():
        command.extend(("--" + name.replace("_", "-"), str(path.absolute())))
    subprocess.run(command, check=True)
