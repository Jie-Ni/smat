"""SMAT team self-model as a drop-in CLI for your own agent workflows.

Self-contained (no dependency on the smat package) so the skill folder can be
copied into any project. The logic mirrors ``src/smat/self_model.py`` and the
constants of the paper: EWMA decay lambda = 0.9, refresh every k = 5 records,
blind-spot rule = rank correlation < 0.60 over the most recent min(|L|, 10)
observations with at least 5 observations, dispatch penalty delta = 0.10 when
the mean confidence residual exceeds 0.15, full-ensemble floor 0.60.

State lives in ``.smat/state.json`` in the working directory.

Commands:
    init      --agents a,b,c --categories x,y,z     create/overwrite the state
    dispatch  --category x                          who should take this task?
    record    --agent a --category x --confidence 4 --outcome success|failure
    status                                           capability matrix + blind spots
    reset                                            clear the log but keep config
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

STATE = Path(".smat/state.json")

K_REFRESH = 5
LAMBDA = 0.90
TAU = 0.60
WINDOW = 10
MIN_OBS = 5
DELTA = 0.10
TRIGGER = 0.15
FLOOR = 0.60


def _load() -> dict:
    if not STATE.exists():
        raise SystemExit("no state found - run: python smat_team.py init --agents ... --categories ...")
    return json.loads(STATE.read_text(encoding="utf-8"))


def _save(s: dict) -> None:
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(s, indent=2), encoding="utf-8")


def _records(s: dict, agent: str, cat: str) -> list[dict]:
    return [r for r in s["log"] if r["agent"] == agent and r["category"] == cat]


def _rank_corr(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 1.0

    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            mid = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = mid
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    return 1.0 if dx == 0 or dy == 0 else num / (dx * dy)


def _refresh(s: dict) -> None:
    s["c_hat"], s["blind_spots"], s["residuals"] = {}, [], {}
    for agent in s["agents"]:
        for cat in s["categories"]:
            recs = _records(s, agent, cat)
            if not recs:
                continue
            key = f"{agent}|{cat}"
            num = den = 0.0
            m = len(recs)
            for i, r in enumerate(recs, start=1):
                w = LAMBDA ** (m - i)
                num += w * (1.0 if r["outcome"] == "success" else 0.0)
                den += w
            s["c_hat"][key] = round(num / den, 4)
            window = recs[-WINDOW:]
            if len(window) >= MIN_OBS:
                rho = _rank_corr([r["confidence"] for r in window],
                                 [1.0 if r["outcome"] == "success" else 0.0 for r in window])
                if rho < TAU:
                    s["blind_spots"].append(key)
            s["residuals"][key] = round(sum(
                abs(r["confidence"] / 5.0 - (1.0 if r["outcome"] == "success" else 0.0))
                for r in recs) / len(recs), 4)


def cmd_init(args) -> None:
    s = {"agents": [a.strip() for a in args.agents.split(",")],
         "categories": [c.strip() for c in args.categories.split(",")],
         "log": [], "c_hat": {}, "blind_spots": [], "residuals": {}}
    _save(s)
    print(f"initialised: {len(s['agents'])} agents x {len(s['categories'])} categories -> {STATE}")


def cmd_dispatch(args) -> None:
    s = _load()
    cat = args.category
    if cat not in s["categories"]:
        raise SystemExit(f"unknown category '{cat}' (known: {', '.join(s['categories'])})")

    def score(agent: str) -> float:
        key = f"{agent}|{cat}"
        c = s["c_hat"].get(key, 0.5)
        e = s["residuals"].get(key, 0.0)
        return c - (DELTA if e > TRIGGER else 0.0)

    observed = [a for a in s["agents"] if f"{a}|{cat}" in s["c_hat"]]
    if not observed:
        # cold start: explore the least-observed agent
        primary = min(s["agents"], key=lambda a: len(_records(s, a, cat)))
        print(json.dumps({"primary": primary, "verifier": None, "full_ensemble": False,
                          "note": "cold start - no observations for this category yet"}))
        return
    ranked = sorted(s["agents"], key=score, reverse=True)
    primary = ranked[0]
    verifier = ranked[1] if f"{primary}|{cat}" in s["blind_spots"] and len(ranked) > 1 else None
    full = max(s["c_hat"].get(f"{a}|{cat}", 0.0) for a in s["agents"]) < FLOOR
    print(json.dumps({"primary": primary, "verifier": verifier, "full_ensemble": full}))


def cmd_record(args) -> None:
    s = _load()
    if args.outcome not in ("success", "failure"):
        raise SystemExit("--outcome must be success or failure")
    s["log"].append({"agent": args.agent, "category": args.category,
                     "confidence": int(args.confidence), "outcome": args.outcome})
    if len(s["log"]) % K_REFRESH == 0:
        _refresh(s)
        print(f"recorded ({len(s['log'])} total) - state refreshed")
    else:
        print(f"recorded ({len(s['log'])} total)")
    _save(s)


def cmd_status(args) -> None:
    s = _load()
    print(f"log: {len(s['log'])} records | agents: {', '.join(s['agents'])}")
    header = "category".ljust(24) + "".join(a[:12].ljust(14) for a in s["agents"])
    print(header)
    for cat in s["categories"]:
        row = cat[:22].ljust(24)
        for a in s["agents"]:
            v = s["c_hat"].get(f"{a}|{cat}")
            cell = "-" if v is None else f"{v:.2f}"
            if f"{a}|{cat}" in s["blind_spots"]:
                cell += "!"
            row += cell.ljust(14)
        print(row)
    if s["blind_spots"]:
        print("blind spots (!): " + ", ".join(s["blind_spots"]))


def cmd_reset(args) -> None:
    s = _load()
    s.update({"log": [], "c_hat": {}, "blind_spots": [], "residuals": {}})
    _save(s)
    print("log cleared; agents/categories kept")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init"); p.add_argument("--agents", required=True)
    p.add_argument("--categories", required=True); p.set_defaults(fn=cmd_init)
    p = sub.add_parser("dispatch"); p.add_argument("--category", required=True)
    p.set_defaults(fn=cmd_dispatch)
    p = sub.add_parser("record"); p.add_argument("--agent", required=True)
    p.add_argument("--category", required=True)
    p.add_argument("--confidence", required=True, type=int, choices=range(1, 6))
    p.add_argument("--outcome", required=True); p.set_defaults(fn=cmd_record)
    p = sub.add_parser("status"); p.set_defaults(fn=cmd_status)
    p = sub.add_parser("reset"); p.set_defaults(fn=cmd_reset)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
