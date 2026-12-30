"""Markdown report and a dependency-free SVG chart."""

from __future__ import annotations

import numpy as np

from .analyze import Analysis
from .data import PlantLog
from .planner import Advice, Plan, expected_cost, fixed_calendar

MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
LABELS = {
    "rain": "rain", "wash": "wash", "unlogged-wash": "cleaned, reason not logged",
    "string-fault": "STRING FAULT", "repair": "repair", "dust-storm": "dust storm",
}


def policy_table(plan: Plan) -> list[tuple[str, float, float]]:
    rows = [("never wash", None), ("every 14 days", 14), ("every 30 days", 30), ("every 60 days", 60)]
    out = [(n, *expected_cost(plan.site, fixed_calendar(d), plan.price, plan.wash_cost)) for n, d in rows]
    out.append(("**planner**", *expected_cost(plan.site, plan.threshold, plan.price, plan.wash_cost)))
    return out


def markdown(log: PlantLog, result: Analysis, plan: Plan, advice: Advice) -> str:
    last = 1 - result.soiling[-1]
    spread = ""
    if result.interval:
        spread = f" (rough range {result.interval[0]:.1%} to {result.interval[1]:.1%})"
    lines = [
        "# PV soiling report", "",
        f"{log.dates[0]} to {log.dates[-1]}, {np.isfinite(result.index).sum()} usable days "
        f"of {log.n_days}.", "",
        f"- **Dust loss:** {result.soiling_loss:.1%} of clean output, "
        f"{result.soiling_kwh:,.0f} kWh, worth {result.soiling_kwh * plan.price:,.0f}{spread}",
        f"- **Dead strings:** {result.fault_loss:.1%}, {result.fault_kwh:,.0f} kWh. "
        "Washing does not bring this back.",
        f"- **Dust on the panels now:** {last:.1%}",
        f"- **Decision for {log.dates[-1]}:** " + (
            f"WASH. Expected gain over waiting: {advice.saving:,.0f}" if advice.wash else
            f"WAIT. Washing now would cost {-advice.saving:,.0f} more than waiting"
        ), "",
    ]
    lines += [f"> **Warning:** {w}" for w in result.warnings] + ([""] if result.warnings else [])
    lines += ["## When to wash", "", f"Price {plan.price:g} per kWh, {plan.wash_cost:g} per wash.", "",
              "| Month | Dust per day | Wash when loss reaches |", "|---|---|---|"]
    middle = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
    for m, limit in enumerate(plan.threshold[middle]):
        text = "do not wash" if np.isinf(limit) else f"{limit:.1%}"
        lines.append(f"| {MONTHS[m]} | {plan.site.rate[m]:.2%} | {text} |")
    lines += ["", "| Policy | Expected cost per year | Washes |", "|---|---|---|"]
    lines += [f"| {n} | {c:,.0f} | {w:.1f} |" for n, c, w in policy_table(plan)]
    lines += ["", "## Events", "", "| Date | Event | Change | Detail |", "|---|---|---|---|"]
    lines += [f"| {log.dates[e.day]} | {LABELS[e.kind]} | {e.change:+.1%} | {e.note} |"
              for e in result.events]
    return "\n".join(lines) + "\n"


def svg(log: PlantLog, result: Analysis, width: int = 960, height: int = 380) -> str:
    """Measured days, the fitted sawtooth and what caused each jump."""
    left, right, top, bottom = 52, 16, 58, 34
    relative = result.index / result.baseline
    fit = result.soiling * result.strings
    low = float(np.floor((min(np.nanquantile(relative, 0.005), fit.min()) - 0.02) * 10) / 10)
    high = 1.05
    span = max(log.n_days - 1, 1)

    def px(day):
        return left + (width - left - right) * day / span

    def py(value):
        return top + (height - top - bottom) * (high - value) / (high - low)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        'font-family="system-ui, sans-serif" font-size="12" role="img" '
        'aria-label="Daily PV output relative to a clean plant">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left}" y="20" font-size="15" font-weight="600" fill="#1b2733">'
        "Output relative to a clean, healthy plant</text>",
    ]
    for tick in np.arange(low, 1.001, 0.1):
        y = py(tick)
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e3e8ed"/>')
        out.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#5b6b7a">{tick:.0%}</text>')
    for d, date in enumerate(log.dates):
        if str(date).endswith("-01"):
            out.append(f'<text x="{px(d):.1f}" y="{height - 12}" fill="#5b6b7a">'
                       f"{MONTHS[int(str(date)[5:7]) - 1]}</text>")
    # Shade the part of the loss that washing cannot recover.
    for d in np.flatnonzero(result.strings < 1):
        y0, y1 = py(1.0), py(result.strings[d])
        out.append(f'<rect x="{px(d):.1f}" y="{y0:.1f}" width="{px(1) - px(0) + .3:.2f}" '
                   f'height="{y1 - y0:.1f}" fill="#d9480f" fill-opacity="0.22"/>')
    for d in np.flatnonzero(np.isfinite(relative) & (relative >= low) & (relative <= high)):
        out.append(f'<circle cx="{px(d):.1f}" cy="{py(relative[d]):.1f}" r="1.7" fill="#8fa3b5"/>')
    points = " ".join(f"{px(d):.1f},{py(v):.1f}" for d, v in enumerate(fit))
    out.append(f'<polyline points="{points}" fill="none" stroke="#0b5cad" stroke-width="2"/>')
    marks = {"wash": "#0b8457", "unlogged-wash": "#0b8457", "rain": "#3b9ddd", "dust-storm": "#a66a00"}
    for e in result.events:
        if e.kind in marks:
            out.append(f'<path d="M{px(e.day):.1f} {top - 2} l-4 -8 h8 z" fill="{marks[e.kind]}"/>')
    x = left
    for colour, label in (("#8fa3b5", "measured day"), ("#0b5cad", "fit"), ("#d9480f", "dead strings"),
                          ("#0b8457", "wash"), ("#3b9ddd", "rain"), ("#a66a00", "dust storm")):
        out.append(f'<circle cx="{x + 4}" cy="35" r="4" fill="{colour}"/>')
        out.append(f'<text x="{x + 13}" y="39" fill="#1b2733">{label}</text>')
        x += 34 + 7 * len(label)
    return "\n".join([*out, "</svg>"]) + "\n"
