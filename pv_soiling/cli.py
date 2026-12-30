"""Command line: demo, analyze, benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import benchmark
from .analyze import analyze
from .data import Plant, PlantLog, read_csv, write_csv
from .planner import advise, learn_site, optimise
from .report import markdown, svg
from .simulate import CLIMATES, simulate


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pv_soiling", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    money = argparse.ArgumentParser(add_help=False)
    money.add_argument("--price", type=float, default=0.10, help="value of one kWh")
    money.add_argument("--wash-cost", type=float, default=60.0, help="cost of one full wash")
    money.add_argument("--rain", type=float, nargs="*", default=[], metavar="P",
                       help="chance (0-1) of a cleaning rain for tonight and the next nights")
    money.add_argument("--bootstrap", type=int, default=100, help="resamples for the interval, 0 = off")
    money.add_argument("--out", type=Path, default=Path("out"), help="output folder")

    demo = sub.add_parser("demo", parents=[money], help="simulate a plant and analyse it")
    demo.add_argument("--climate", choices=sorted(CLIMATES), default="gulf-desert")
    demo.add_argument("--seed", type=int, default=3)

    real = sub.add_parser("analyze", parents=[money], help="analyse an hourly CSV log")
    real.add_argument("csv", type=Path)
    real.add_argument("--kwp", type=float, required=True, help="DC nameplate power")
    real.add_argument("--ac-limit", type=float, required=True, help="inverter AC limit in kW")
    real.add_argument("--strings", type=int, required=True, help="number of parallel strings")
    real.add_argument("--cleaned", nargs="*", default=[], metavar="YYYY-MM-DD", help="known wash dates")

    bench = sub.add_parser("benchmark", help="score the method on simulated plants")
    bench.add_argument("--plants", type=int, default=20)
    return parser


def _run(log: PlantLog, plant: Plant, args: argparse.Namespace) -> None:
    result = analyze(log, plant, bootstrap=args.bootstrap)
    plan = optimise(learn_site(log, result), args.price, args.wash_cost)
    last = log.dates[-1]
    # Day of a 365-day year; 31 December of a leap year shares a day with the 30th.
    today = min(int((last - last.astype("datetime64[Y]")).astype(int)), 364)
    advice = advise(plan, today, float(1 - result.soiling[-1]), args.rain)
    text = markdown(log, result, plan, advice)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text(text, encoding="utf-8")
    (args.out / "chart.svg").write_text(svg(log, result), encoding="utf-8")
    print(text)
    print(f"Wrote {args.out / 'report.md'} and {args.out / 'chart.svg'}")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "benchmark":
            print(benchmark.report(args.plants))
        elif args.command == "demo":
            plant = Plant()
            log, truth = simulate(args.climate, seed=args.seed, plant=plant)
            args.out.mkdir(parents=True, exist_ok=True)
            write_csv(log, args.out / "plant.csv")
            _run(log, plant, args)
            clean, dust, _ = benchmark.energy(log, plant, truth.system, truth.soiling, truth.strings)
            print(f"Simulated truth: dust loss {dust / np.sum(clean):.1%}")
        else:
            plant = Plant(kwp=args.kwp, ac_limit_kw=args.ac_limit, n_strings=args.strings)
            _run(read_csv(args.csv, args.cleaned), plant, args)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0
