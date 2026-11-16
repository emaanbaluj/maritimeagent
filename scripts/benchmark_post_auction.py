"""Paired benchmark: the lab-default receive() against the post-auction planner, with identical bidding.

Not handed in. Every simulation runs in its own temporary directory (MABLE writes into the working directory).

    .venv/Scripts/python.exe scripts/benchmark_post_auction.py --seeds 5 --output benchmark.csv
"""
import argparse
import csv
import os
import statistics
import sys
from time import perf_counter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import group1  # noqa: E402
from tests.support import run_simulation  # noqa: E402

FLEETS = {"1S1A1V": (1, 1, 1), "2S1A0V": (2, 1, 0), "0S2A2V": (0, 2, 2)}
LOADS = (5, 10)


class DefaultReceiveCompany(group1.Company1):
    """Company1 with the lab-default receive(): first vessel whose appended schedule verifies (the baseline)."""
    receive_times = []

    def receive(self, contracts, auction_ledger=None, *args, **kwargs):
        started = perf_counter()
        trades = [one_contract.trade for one_contract in contracts]
        scheduling_proposal = self.propose_schedules(trades)
        self.apply_schedules(scheduling_proposal.schedules)
        DefaultReceiveCompany.receive_times.append(perf_counter() - started)


def company_metrics(run):
    names = run.metrics["company_names"]
    company_id = next(key for key, name in names.items() if name == "Company1")
    fuel_cost = run.metrics["company_metrics"][company_id]["fuel_cost"]
    penalty = run.metrics["global_metrics"]["penalty"][company_id]
    revenue = sum(outcome["payment"]
                  for auction in run.metrics["global_metrics"]["auction_outcomes"]
                  for outcome in auction.get(company_id, []))
    return revenue, fuel_cost, penalty, revenue - fuel_cost - penalty


def run_one(variant, fleet_name, load, seed, auctions):
    DefaultReceiveCompany.receive_times = []
    company_class = DefaultReceiveCompany if variant == "default" else group1.Company1
    run = run_simulation(seed=seed, trades_per_auction=load, auctions=auctions, fleet=FLEETS[fleet_name],
                         company_class=company_class)
    revenue, fuel_cost, penalty, income = company_metrics(run)
    if variant == "default":
        times = DefaultReceiveCompany.receive_times
        mismatches = 0
    else:
        times = [result.runtime for result in run.results]
        mismatches = sum(len(result.rejections) for result in run.results)
    return {
        "variant": variant, "fleet": fleet_name, "trades_per_auction": load, "seed": seed, "auctions": auctions,
        "awards": len(run.contracts), "delivered": sum(contract.fulfilled for contract in run.contracts),
        "mable_rejections": len(run.rejections), "model_mismatches": mismatches,
        "exceptions": sum("exception" in error for error in run.errors),
        "max_receive_s": round(max(times, default=0.0), 4), "revenue": round(revenue, 2),
        "fuel_cost": round(fuel_cost, 2), "penalty": round(penalty, 2), "income": round(income, 2),
    }


def summarise(rows):
    print()
    header = ("variant", "runs", "awards", "delivered", "rejections", "mismatches", "exceptions", "max_receive_s",
              "revenue", "fuel_cost", "penalty", "income")
    print(" | ".join(header))
    for variant in sorted({row["variant"] for row in rows}):
        selected = [row for row in rows if row["variant"] == variant]
        print(" | ".join(str(value) for value in (
            variant, len(selected), sum(r["awards"] for r in selected), sum(r["delivered"] for r in selected),
            sum(r["mable_rejections"] for r in selected), sum(r["model_mismatches"] for r in selected),
            sum(r["exceptions"] for r in selected), max(r["max_receive_s"] for r in selected),
            round(sum(r["revenue"] for r in selected)), round(sum(r["fuel_cost"] for r in selected)),
            round(sum(r["penalty"] for r in selected)), round(sum(r["income"] for r in selected)))))
    by_key = {}
    for row in rows:
        by_key.setdefault((row["fleet"], row["trades_per_auction"], row["seed"]), {})[row["variant"]] = row
    gains = [pair["post_auction"]["income"] - pair["default"]["income"]
             for pair in by_key.values() if {"default", "post_auction"} <= pair.keys()]
    fuel = [(pair["post_auction"]["fuel_cost"], pair["default"]["fuel_cost"])
            for pair in by_key.values() if {"default", "post_auction"} <= pair.keys()]
    if gains:
        print(f"\npaired income gain (post_auction - default) over {len(gains)} runs: "
              f"mean {statistics.mean(gains):.1f}, median {statistics.median(gains):.1f}, "
              f"better in {sum(g > 0 for g in gains)}, equal in {sum(g == 0 for g in gains)}, "
              f"worse in {sum(g < 0 for g in gains)}")
        new, old = sum(f[0] for f in fuel), sum(f[1] for f in fuel)
        print(f"total fuel cost {old:.0f} -> {new:.0f} ({100 * (new - old) / old:+.1f}%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=5, help="seeds 1..N")
    parser.add_argument("--auctions", type=int, default=12)
    parser.add_argument("--variants", nargs="+", default=["default", "post_auction"],
                        choices=["default", "post_auction"])
    parser.add_argument("--output", help="CSV file for the per-run rows")
    arguments = parser.parse_args()
    rows = []
    for fleet_name in FLEETS:
        for load in LOADS:
            for seed in range(1, arguments.seeds + 1):
                for variant in arguments.variants:
                    row = run_one(variant, fleet_name, load, seed, arguments.auctions)
                    rows.append(row)
                    print(", ".join(f"{key}={value}" for key, value in row.items()), flush=True)
    if arguments.output:
        with open(arguments.output, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summarise(rows)


if __name__ == "__main__":
    main()
