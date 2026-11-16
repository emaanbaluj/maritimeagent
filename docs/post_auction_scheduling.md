# Post-auction scheduling (`Company1.receive`)

Owner: post-auction scheduling. Bidding (`inform`, `propose_schedules`, `predict_cost`) is unchanged.

Only `group1.py` is handed in, so the scheduler lives there. It sits after `Company1`, in sections headed `# POST-AUCTION: <NAME>`. `tests/`, `scripts/` and this document are development aids and are not submitted.

## What it does

After an auction, `receive()` schedules the contracts **actually won** around the commitments already in the vessels' schedules, and applies only schedules that MABLE has verified. The priorities, in order:

1. **Fulfil every award** whenever possible. A plan that schedules all outstanding awards always beats one that doesn't.
2. **Minimise additional operating cost.** This is the incremental fuel cost of the new routes against the live routes, including MABLE's re-issue surcharge for sailing vessels.
3. **Keep useful positioning** for the auction announced in `pre_inform`. This only decides between plans whose cost is within a small tolerance of the cheapest (near-tie).
4. **Apply and verify.** The best verified plan is queued with `apply_schedules` straight away and replaced only by verified improvements. A timeout or an error therefore never leaves us without a plan.

Existing commitments are never moved or reordered. Nothing is inserted before the first task of a non-empty schedule (the leg in progress).

## Changes to `Company1` (team interface)

| Where | Change |
| --- | --- |
| `__init__(fleet, name)` | New. Calls `super()` and creates `self._post_auction = PostAuctionPlanner()`. The signature and `Data` are unchanged, so the playground spec is unchanged. |
| `pre_inform(trades, time)` | One line stores the announced trades for positioning. **Keep this line** if you implement `pre_inform`. |
| `receive(contracts, auction_ledger=None, ...)` | Delegates to `PostAuctionPlanner.receive(self, contracts)`. Same signature, returns `None`. |

The planner only ever calls `apply_schedules` from `receive`. A schedule queued earlier at the same simulation time, e.g. by bidding code, is replaced, because MABLE installs the **last** `apply_schedules` call per company and time.

## One `receive()` call

1. **Award book**: record the new contracts, deduplicated by trade equality. Outstanding awards are those not yet delivered (no drop-off `CargoTransferEvent` in a journey log) and not in any live schedule. So awards that couldn't be placed earlier, or that MABLE didn't install, are retried. Awards whose latest drop-off has passed are reported once and dropped.
2. If nothing is outstanding: `apply_schedules({})` and return.
3. **Snapshot** each vessel:
   - its live tasks (`get_simple_schedule()`) and cargo hold;
   - its *anchor* (where and when its route model starts);
   - its status (idle, waiting, sailing, handling);
   - the re-issue surcharge (see below).
4. **Start**: the "no change" plan is queued (`apply_schedules({})`).
5. **Stage A**: cheapest insertion in receipt order, materialised, validated and published.
   - If MABLE rejects it (a model mismatch), a **fallback** is published instead. It appends each award to the first vessel, cheapest by estimate, whose schedule copy passes `verify_schedule()`. The fallback doesn't trust the route model's feasibility.
   - If Stage A raises before anything was published, the fallback is also tried before re-raising.
6. **Stage B**: multi-start orderings within the time and evaluation budget, in this order:
   - dynamic *fewest feasible options first*;
   - tightest latest pickup;
   - earliest pickup;
   - highest payment;
   - largest cargo;
   - seeded shuffles.

   Every plan that beats the incumbent is published once validated.
7. **Errors** are logged with a traceback (MABLE's own handler hides it) and re-raised. The last verified plan stays queued.
8. **Report**: `self._post_auction.last_result` (`PostAuctionResult`), one INFO line, and one WARNING per unscheduled award with its reason and estimated default charge.

### Insertion

Each award is tried on every vessel that can carry its cargo type and amount, at every pickup/drop-off position `(p, d)` with `p <= d <= n + 1`. These are `Schedule.add_transportation` indices: the pickup ends at position `p` and the drop-off at `d + 1`. For a non-empty live schedule, `p >= 2`. The cheapest feasible option by incremental cost wins. Each vessel's insertions are recorded in order and replayed on `vessel.schedule.copy()` when the plan is materialised.

### Validation (before every `apply_schedules`)

- `verify_schedule()` on every submitted schedule.
- The task order from `get_simple_schedule()` equals the plan's route, which catches index-mapping errors.
- No trade appears twice across the submitted schedules plus the unchanged live schedules. One duplicate makes MABLE reject the company's whole dict.
- Only outstanding awards were inserted.
- Only vessels whose schedule changes are submitted.

A failing plan is logged as a model/MABLE mismatch, discarded and never published.

## Route and cost model

The route model is a forward simulation from the anchor, with the earliest start everywhere, like MABLE's events and its STN:

- travel time `vessel.get_travel_time(distance)`;
- fuel billed the way MABLE's metrics do it: `get_laden/ballast_consumption(t, distance / t)`, laden if anything is aboard;
- idle fuel while waiting for an earliest window;
- infeasible if an operation **starts** after its latest window (`None` = unbounded);
- loading/unloading time and fuel from the vessel's own methods;
- the cargo hold repeats MABLE's exact float arithmetic (`verify_schedule_cargo` rejects even `2.8e-17` left aboard).

**Incremental cost** of a changed vessel is `(C_new − C_old) − idle_rate · (end_new − end_old) + reissue_surcharge`. Both routes are compared over a common horizon; the earlier-finishing one idles until the other finishes, because MABLE bills idle fuel until the end of the run. The horizon cancels out.

**Partial plans** (not every award can be placed) are ranked by estimated income: Σ payments of scheduled awards − incremental cost − Σ estimated default fuel of unscheduled awards. The playground's breach-of-contract rule (`mable/examples/environment.py`, `_calculate_penalty`) is payment + fuel of the largest-Oil vessel:
- ballast to the origin;
- 2× loading;
- laden to the destination.

Revenue already counts the payment, so only the fuel part matters. The estimate is isolated in `estimated_default_fuel`, in case the competition rule differs.

**Positioning** score: the number of forecast trades some vessel could reach by their latest pickup from where its plan ends (no earlier than the auction time), then the summed cheapest ballast access cost. Forecasts are never put into schedules.

**Selection**: among complete plans, the cheapest. Within `max(0.5 % · |cheapest|, 1.0)` of it, the best positioned plan wins. The window is always measured from the cheapest known plan, so the allowance never compounds. Among partial plans, the same rule applies using estimated income.

## MABLE behaviour this relies on (verified on MABLE 0.0.13.post3)

- `receive` runs via `asyncio.to_thread` with `wait_for(global_agent_timeout)`. Exceptions are caught and logged without a traceback. `apply_new_schedules` runs after every company's `receive`, so a plan queued before a later failure still gets installed (tested by fault injection).
- `network.get_journey_location` returns the journey **origin** for any journey that started before now (a MABLE bug). Replacing the schedule of a sailing vessel therefore regenerates its leg from the origin over the full distance, keeping the original arrival time and starting now. The elapsed part of the leg is billed as idle. The model's surcharge is

  `fuel(D, arrival − now) + idle(now − departed) − fuel(D, arrival − departed)`

  This matched measured fuel deltas to the cent in three paired runs (+44,734.60, +4,051.06, +1,317.08). Re-issuing a **waiting** vessel changed nothing (0.00). For a vessel **handling** cargo, the elapsed handling time is re-billed as idle.
- A sailing vessel can report the port it left as its `location`. A vessel at a port other than its task 1 port is treated as sailing since `journey_log[-1].time`.
- In the default playground (auctions every 720 h), vessels are nearly always empty at auction time. Sailing vessels at auction time appeared only with 15–30 trades per auction.
- `TimeWindowTrade.__hash__` hashes only `time_window`; equality is attribute-based, so deep-copied contracts compare equal. Plain `Trade` objects aren't hashable, and MABLE's own install check would fail on them too.

## Settings (`PostAuctionSettings`, immutable)

| Field | Default | Meaning |
| --- | --- | --- |
| `search_fraction` | 0.6 | No new Stage B construction starts after this share of `global_agent_timeout` (36 s at 60 s). |
| `finalise_fraction` | 0.8 | Nothing is published after this share (48 s at 60 s). |
| `max_evaluations` | 100,000 | Route simulations per call (Stage B). |
| `num_orderings` | 8 | Multi-start orderings, including receipt order and the dynamic one. |
| `positioning_rel_tol` / `positioning_abs_tol` | 0.005 / 1.0 | Near-tie window for positioning. |
| `seed` | 0 | Shuffles use `Random(seed + int(current time))`, so runs are reproducible. |
| `timeout_seconds` | `None` | `None` means the simulation's `global_agent_timeout`. |

Stage A isn't budgeted (it must produce the first plan); in measurements it takes at most about 0.15 s.

## Tests and benchmark (not handed in)

```
.venv/Scripts/python.exe -m unittest discover -s tests -t .
.venv/Scripts/python.exe scripts/benchmark_post_auction.py --seeds 5 --output benchmark.csv
```

- `test_route_model`: costs and times computed by hand, windows (including `None`), capacity, cargo type, exact cargo arithmetic against MABLE's `CargoHold`, anchor rules, re-issue surcharge, incremental cost.
- `test_construction_selection`:
  - never inserting before the leg in progress, and live order kept;
  - each award at most once;
  - empty fleet and unsatisfiable awards reported;
  - the budget stop;
  - the dynamic ordering finding a complete plan that receipt order misses;
  - selection and the near-tie rule;
  - positioning and penalty estimates.
- `test_award_book`: deduplication, retry, delivered vs picked up, expiry.
- `test_integration` (real MABLE in a temp dir):
  - a competitive run;
  - a 30-trades-per-auction solo stress run;
  - a 5 s `global_agent_timeout`;
  - fault injection after Stage A;
  - a forced model mismatch, which publishes the fallback;
  - only changed vessels are submitted.
- `test_submission`: `group1.py` imports alone from an empty directory.

The benchmark compares the lab-default `receive` with this planner under identical bidding. It covers 3 fleet mixes × 2 loads × seeds, 12 auctions each, against MyArchEnemy (1.5) and TheScheduler (1.4).

## Benchmark result

Run on 2026-11-03 with `scripts/benchmark_post_auction.py --seeds 5`:
- 12 auctions;
- fleets 1S1A1V / 2S1A0V / 0S2A2V;
- 5 and 10 trades per auction;
- seeds 1–5;
- competitors MyArchEnemy (1.5) and TheScheduler (1.4);
- 30 paired runs per variant, bidding unchanged.

| Variant | Awards | Delivered | MABLE rejections | Model mismatches | `receive` exceptions | Max `receive` s | Revenue | Fuel cost | Penalty | Income |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lab-default `receive` | 379 | 379 | 0 | – | 133 \* | 0.013 | 442,786 | 787,715 | 0 | −344,929 |
| post-auction planner | 376 | 376 | 0 | 0 | 0 | 0.019 | 450,178 | 671,153 | 0 | −220,975 |

The paired income gain was +4,132 per run on average (median +1,743). The planner did better in 22 of 30 runs, equally in 4 and worse in 4. Total fuel cost fell by 14.8 %.

\* The lab-default `propose_schedules` raises `UnboundLocalError` whenever no contract was won, because `costs` is only assigned inside its loop. That's harmless there, since nothing needed scheduling, but it's a bidding-code bug.

Award sets differ between variants. Bidding (`propose_schedules`) reads the vessels' live schedules, so runs diverge after the first auction; the 4 worse runs won different, fewer awards. Income is negative for both variants because the current bids don't cover cost. That's a bidding matter: `propose_schedules` resets `costs` for every trade, so most bids fall back to 1000.

These totals equal the ones recorded for the earlier, deleted implementation on the same benchmark. With 1–2 awards per call and vessels usually empty at auction time, both find the same cheapest insertions. Stress runs with 15–30 trades per auction (integration tests) are where multi-start orderings beat receipt order.

Playground check (unmodified `main_competition_playground.py`): 11/11 awards delivered, penalty 0, no rejections, no exceptions. `mable overview` income −5,058, against −6,087 and −7,759 for the two example competitors.

## Limitations and assumptions

- The search is bounded, so it does not guarantee optimality. Commitments are never relocated, and there's no local search or backtracking yet. Add those only if benchmarks show plans being left incomplete.
- Sailing vessels with an `OnJourney` location use `start_time` as the schedule head. This is exact unless the leg was already re-issued once while sailing; it is conservative for arrival times.
- The default-charge estimate follows the playground rule from the vessel's projected plan end; the real competition rule may differ.
- A vessel whose live schedule the model considers infeasible keeps it and receives no new awards (logged). This hasn't been observed.
- Two awarded trades with identical attributes count as one (MABLE's trade equality).
- Requires MABLE's default journey logging (`keep_journey_log=True`) to detect deliveries.

## Borrowed concepts

The AAMAS winning-team paper (`aamas-winners.pdf`) discusses multi-start insertion and separating post-auction from pre-auction scheduling; cite it in the group report. The implementation is this project's own, including the cost model, re-issue surcharge, orderings, selection rule and positioning score.
