"""Flatten the preliminary tournament results into one row per auctioned trade.

Usage:
    python3 analysis/build_trade_table.py [prelim_dir] [out_csv]

Defaults read .local-context/prelim_tournament/prelim_tournament and write
analysis/prelim_trades.csv. Standard library only.

Sea distances come from mable_resources/precomputed_routes.pickle. That file
holds MABLE Route objects, so it is read with a restricted unpickler that maps
only that one class to a plain stub and refuses everything else.
"""
import csv
import glob
import json
import math
import os
import pickle
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRELIM = os.path.join(ROOT, '.local-context', 'prelim_tournament', 'prelim_tournament')
ROUTES = os.path.join(ROOT, 'mable_resources', 'precomputed_routes.pickle')
RESERVE_BID = 10000.0  # Company0 bids this on every trade.


class _Route:
    def __setstate__(self, state):
        self.__dict__.update(state)


class _RouteUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('mable.extensions.world_ports', 'Route'):
            return _Route
        raise pickle.UnpicklingError(f'refusing to load {module}.{name}')


def load_sea_distances(path=ROUTES):
    with open(path, 'rb') as handle:
        routes = _RouteUnpickler(handle).load()
    return {key: float(value[0].length) for key, value in routes.items() if value}


def great_circle_nm(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (a['latitude'], a['longitude'],
                                                b['latitude'], b['longitude']))
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 3440.065 * math.asin(math.sqrt(h))


def fleet_type(info, position):
    """Fleet given to the company at result key `position`, from the README's rules.

    `order` lists company NUMBERS in fleet-assignment order, and the result keys
    follow that order: key i is Company<order[i]>. So the key itself is the rank.
    """
    order = [int(x) for x in info['order'].split(',')]
    assert 0 <= position < len(order)
    rank = position
    name = info['name']
    if name == 'OneBig':
        return 'large' if rank == 0 else 'small'
    if name == 'OneSmall':
        return 'small' if rank == 0 else 'large'
    if name == 'HalfSmallHalfBig':
        return 'large' if rank < 12 else 'small'
    return {'BalancedFleet': 'balanced', 'SmallVesselsFleet': 'small',
            'MediumVesselsFleet': 'medium', 'LargeVesselsFleet': 'large'}[name]


FIELDS = ['tournament', 'run', 'scenario', 'seed', 'auction', 'auction_time',
          'origin', 'destination', 'sea_nm', 'distance_source', 'amount', 'cargo_type',
          'earliest_pickup', 'latest_pickup', 'earliest_drop', 'latest_drop',
          'lead_time', 'pickup_window', 'total_window',
          'winner', 'winner_fleet', 'payment', 'fulfilled', 'reserve_paid',
          'payment_per_nm', 'payment_per_kt_nm']


def rows_for_run(path, tournament, distances):
    data = json.load(open(path))
    info = data['info']
    names = data['company_names']
    run = os.path.basename(os.path.dirname(path))
    for auction_index, auction in enumerate(data['global_metrics']['auction_outcomes']):
        for key, contracts in auction.items():
            for contract in contracts:
                trade = contract['trade']
                origin, destination = trade['origin_port'], trade['destination_port']
                pair = origin['name'] + destination['name']
                reverse = destination['name'] + origin['name']
                if pair in distances:
                    sea, source = distances[pair], 'sea'
                elif reverse in distances:
                    sea, source = distances[reverse], 'sea_reverse'
                else:
                    sea, source = great_circle_nm(origin, destination), 'great_circle'
                ep, lp, ed, ld = trade['time_window']
                payment = contract['payment']
                yield {
                    'tournament': tournament, 'run': run, 'scenario': info['name'],
                    'seed': info['seed'], 'auction': auction_index, 'auction_time': trade['time'],
                    'origin': origin['name'], 'destination': destination['name'],
                    'sea_nm': round(sea, 2), 'distance_source': source,
                    'amount': round(trade['amount'], 2), 'cargo_type': trade['cargo_type'],
                    'earliest_pickup': ep, 'latest_pickup': lp,
                    'earliest_drop': ed, 'latest_drop': ld,
                    'lead_time': ep - trade['time'], 'pickup_window': lp - ep,
                    'total_window': ld - ep,
                    'winner': names[key], 'winner_fleet': fleet_type(info, int(key)),
                    'payment': round(payment, 4), 'fulfilled': contract.get('fulfilled'),
                    'reserve_paid': math.isclose(payment, RESERVE_BID),
                    'payment_per_nm': round(payment / sea, 6) if sea > 0 else '',
                    'payment_per_kt_nm': round(payment / (trade['amount'] / 1000 * sea), 8)
                    if sea > 0 and trade['amount'] > 0 else '',
                }


def main():
    prelim = sys.argv[1] if len(sys.argv) > 1 else PRELIM
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'analysis', 'prelim_trades.csv')
    distances = load_sea_distances()
    count = 0
    with open(out, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for tournament in ('t20', 't40'):
            for path in sorted(glob.glob(os.path.join(prelim, tournament, '*', 'metrics_*.json'))):
                for row in rows_for_run(path, tournament, distances):
                    writer.writerow(row)
                    count += 1
    print(f'wrote {count} trades to {out}')


if __name__ == '__main__':
    main()
