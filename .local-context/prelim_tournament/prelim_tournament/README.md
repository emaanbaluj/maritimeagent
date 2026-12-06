# COMP6203 preliminary tournament results

This folder holds one results file per run for the two preliminary tournaments:

- `t20/`: 20 trades per monthly auction
- `t40/`: 40 trades per monthly auction

Each tournament has 62 runs, and each run has 12 monthly auctions.

Your agent appears as **CompanyN**, where N is your group number. If your submission was labelled Group0, your agent is **Company22**; please tell us your group number. **Company0** is a reserve-price agent: it bids 10,000 on every trade, so it almost never wins.

## Runs

Each run's folder is named `<scenario>_s<seed>_o<order>` and holds one `metrics_competition_*.json` file. The `info` block at the bottom of that file repeats the scenario (`name`), the seed and the order in which fleets were assigned (`order`).

| Scenario | Runs per tournament | Fleets |
|---|---|---|
| BalancedFleet | 1 | Equal numbers of small, medium and large ships for everyone |
| SmallVesselsFleet | 1 | Small ships for everyone |
| MediumVesselsFleet | 1 | Medium ships for everyone |
| LargeVesselsFleet | 1 | Large ships for everyone |
| HalfSmallHalfBig | 12 | Large ships for the first 12 companies in `order`, small for the rest |
| OneBig | 23 | Large ships for the first company in `order`, small for the rest |
| OneSmall | 23 | Small ships for the first company in `order`, large for the rest |

The last three scenarios rotate `order` between runs (`_o0`, `_o1`, …), so every company gets each fleet type.

## Working out income

```
income = sum of payments won − fuel cost − penalty
```

This is the same calculation the course's tournament analysis uses. In the JSON, companies are keyed by **position** (`"0"`, `"1"`, …), not by group number. Look the key up in `company_names` first, because the order changes between runs:

- **Payments:** `payment` of each item in `global_metrics.auction_outcomes[i][key]`, for every auction `i`
- **Fuel cost:** `company_metrics[key].fuel_cost`
- **Penalty:** `global_metrics.penalty[key]`, charged for won cargo that was not delivered

For example, in Python:

```python
import json

d = json.load(open("t20/BalancedFleet_s0_o0/metrics_competition_....json"))
g = d["global_metrics"]
for key, name in d["company_names"].items():
    payments = sum(x["payment"] for auction in g["auction_outcomes"] for x in auction.get(key, []))
    income = payments - d["company_metrics"][key].get("fuel_cost", 0) - g["penalty"][key]
    print(name, round(income))
```

Almost every income is negative. Idle ships burn fuel, and 20–40 trades a month shared by 23 companies doesn't pay for it. In the final tournament, marks depend on how you rank against the other agents in each run, so compare your income with the others in the same file, not with zero.
