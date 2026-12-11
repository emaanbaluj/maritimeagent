"""Tournament-style local tests: compare candidate agents in identical games.

Each game puts ONE candidate (as Company1) into a fixed field of opponents with
9-ship fleets, a reserve agent and 12 monthly auctions. Every candidate plays
the same (scenario, seed, trades) games, so their results can be compared
directly. Run from the repository root with the project's .venv:

    .venv/bin/python evaluation/tournament_sim.py run --out results/sim-step1 \
        --candidates prelim current step1 --scenarios balanced onebig_us onesmall_us \
        --seeds 1 2 3 --trades 20 40 --workers 4
    .venv/bin/python evaluation/tournament_sim.py summary results/sim-step1
    .venv/bin/python evaluation/tournament_sim.py compare results/sim-step1 current group1

--field noreserve removes the reserve agent, --field clean also removes the
reckless bidder (use a separate --out folder per field).

`run` skips games that already have a result, so it can be resumed.
"""
import argparse
import concurrent.futures
import glob
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CANDIDATE_DIR = REPO / 'evaluation' / 'candidates'
CANDIDATES = {
    'prelim': CANDIDATE_DIR / 'group1_prelim.py',     # the agent submitted to the prelim
    'prelim_anis': CANDIDATE_DIR / 'group1_prelim_anis.py',  # commit 83e3888 (origin/anis), 26 Nov 16:07
    'current': CANDIDATE_DIR / 'group1_current.py',   # group1.py as of the test snapshot
    'step1': CANDIDATE_DIR / 'group1_step1.py',       # current + safety factor
    'learned': CANDIDATE_DIR / 'group1_learned.py',   # current + bidding_policy='learned'
    'group1': REPO / 'group1.py',                     # the live working file (opponent model removed 8 Dec)
    'gobig': CANDIDATE_DIR / 'group1_gobig.py',       # group1 + bid 9,000 when no rival is likely to bid
    'typed': CANDIDATE_DIR / 'group1_typed.py',       # group1 + Bayesian rival-type model deciding go-big
    'trimmed': CANDIDATE_DIR / 'group1_trimmed.py',   # frozen copy of group1.py at e31125d (used as rivals)
    'idlefix': CANDIDATE_DIR / 'group1_idlefix.py',   # group1 bidding the incremental cost (idle fuel credited), no standalone floor
    'archetype': CANDIDATE_DIR / 'group1_archetype.py',          # group1 + archetype opponent model (learning on)
    'archetype_off': CANDIDATE_DIR / 'group1_archetype_off.py',  # the same with k and reckless frozen at the prior
    'tradelog': CANDIDATE_DIR / 'group1_tradelog.py',            # group1's bids + a per-trade log (analysis only)
    'value': CANDIDATE_DIR / 'group1_value.py',                  # group1, planner ranks plans by expected profit
    'value_first': CANDIDATE_DIR / 'group1_value_first.py',      # value, with the value-first ordering tried first
    'value_tradelog': CANDIDATE_DIR / 'group1_value_tradelog.py',  # value + the per-trade log (analysis only)
    # Final agent and its ablations, each with a full per-trade log (eval_base.py)
    **{f'eval_{name}': CANDIDATE_DIR / f'eval_{name}.py' for name in (
        'full', 'nolearn', 'nostay', 'plancost', 'expcost', 'greedy', 'multistart')},
}
RESOURCE_FILES = ['precomputed_routes.pickle', 'routing_graph_world_mask.pkl',
                  'time_transition_distribution.csv', 'port_cargo_weight_distribution.csv',
                  'port_trade_frequency_distribution.csv', 'ports.csv']
SHIPS = 9
FLEET_SHIPS = {  # (suezmax, aframax, vlcc); labels follow the prelim results
    'small': (SHIPS, 0, 0),
    'medium': (0, SHIPS, 0),
    'large': (0, 0, SHIPS),
    'balanced': (3, 3, 3),
}
# Opponent field: (company name, kind). Company1 (the candidate) is added separately.
FIELD = [
    ('Company0', 'reserve'),
    ('PrelimAgent', 'prelim'),
    ('Reckless', 'reckless'),
    ('CostPlus100', 1.0),
    ('CostPlus115', 1.15),
    ('CostPlus130', 1.3),
    ('CostPlus150', 1.5),
    ('ShortFirst140', 'short1.4'),
]
# Field variants. 'standard' is the prelim-like field above; the others remove the
# reserve agent and/or the reckless bidder, to test strategies that only pay off
# when nobody else bids.
FIELDS = {
    'standard': FIELD,
    'noreserve': [entry for entry in FIELD if entry[1] != 'reserve'],
    'clean': [entry for entry in FIELD if entry[1] not in ('reserve', 'reckless')],
    'noreckless': [entry for entry in FIELD if entry[1] != 'reckless'],
}
# A final-like field: 22 rivals (23 companies, as in the prelim), mixing the behaviours seen
# there with stronger agents, since other groups will have improved too:
#   pro         frozen copy of our own group1 (competent: verified cost, good scheduling)
#   markupX     the same agent adding a fixed markup X (a group that bids above cost)
#   under       our prelim agent without its opponent learning (underprices bundles)
#   reckless    bids on everything, even cargo its ships cannot carry (like prelim Company4)
#   float       cost-plus agents that ignore empty repositioning (several prelim agents)
FINAL_FIELD = [
    ('Company0', 'reserve'),
    ('Pro1', 'pro'), ('Pro2', 'pro'), ('Pro3', 'pro'), ('Pro4', 'pro'),
    ('Margin125', 'markup1.25'), ('Margin150', 'markup1.5'),
    ('Under1', 'under'), ('Under2', 'under'), ('Under3', 'under'),
    ('Reckless', 'reckless'),
    ('CostPlus100', 1.0), ('CostPlus110', 1.1), ('CostPlus115', 1.15), ('CostPlus120', 1.2),
    ('CostPlus125', 1.25), ('CostPlus130', 1.3), ('CostPlus140', 1.4), ('CostPlus150', 1.5),
    ('CostPlus175', 1.75), ('CostPlus200', 2.0),
    ('ShortFirst140', 'short1.4'),
]
FIELDS['final'] = FINAL_FIELD
FIELDS['final_noreserve'] = [entry for entry in FINAL_FIELD if entry[1] != 'reserve']   # 22 companies
FIELDS['final_noreckless'] = [entry for entry in FINAL_FIELD if entry[1] != 'reckless']  # 22 companies
# Prelim runs per tournament size (62): which share of runs each of our roles takes.
FINAL_WEIGHTS = {'onebig_rival': 22, 'onesmall_rival': 22, 'onebig_us': 1, 'onesmall_us': 1,
                 'halfhalf_us_large': 6, 'halfhalf_us_small': 6,
                 'balanced': 1, 'all_small': 1, 'all_medium': 1, 'all_large': 1}
SPECIAL_RIVALS = ['Pro1', 'Reckless', 'CostPlus130']   # who gets the special fleet, by seed


def final_layout(scenario, seed, field='final'):
    """Fleet layout for the 23-company final-like field (and its variants without one kind)."""
    names = [name for name, _ in FINAL_FIELD]
    present = {name for name, _ in FIELDS[field]}
    specials = [name for name in SPECIAL_RIVALS if name in present]   # the special fleet must exist
    special = specials[(seed - 1) % len(specials)]
    our_half = {name: None for name in names[1::2]}   # 11 rivals of mixed kinds
    layouts = {
        'balanced': {'default': 'balanced'},
        'all_small': {'default': 'small'}, 'all_medium': {'default': 'medium'}, 'all_large': {'default': 'large'},
        'onebig_us': {'Company1': 'large', 'default': 'small'},
        'onebig_rival': {special: 'large', 'default': 'small'},
        'onesmall_us': {'Company1': 'small', 'default': 'large'},
        'onesmall_rival': {special: 'small', 'default': 'large'},
        'halfhalf_us_large': {'Company1': 'large', **{n: 'large' for n in our_half}, 'default': 'small'},
        'halfhalf_us_small': {'Company1': 'small', **{n: 'small' for n in our_half}, 'default': 'large'},
    }
    return layouts[scenario]


def markup_agent(base, factor):
    """A team agent that adds a fixed markup to every bid."""
    from mable.transport_operation import Bid

    class Markup(base):
        def inform(self, trades, *args, **kwargs):
            return [Bid(amount=bid.amount * factor, trade=bid.trade)
                    for bid in super().inform(trades, *args, **kwargs)]
    return Markup
# Scenario -> fleet for Company1 and the fleet for each field company (by name; default for the rest).
SCENARIOS = {
    'balanced': {'Company1': 'balanced', 'default': 'balanced'},
    'onebig_us': {'Company1': 'large', 'default': 'small'},
    'onebig_rival': {'Company1': 'small', 'CostPlus130': 'large', 'default': 'small'},
    'onesmall_us': {'Company1': 'small', 'default': 'large'},
    'halfhalf_us_large': {'Company1': 'large', 'Company0': 'large', 'PrelimAgent': 'large',
                          'Reckless': 'large', 'CostPlus100': 'large', 'default': 'small'},
    'halfhalf_us_small': {'Company1': 'small', 'Company0': 'small', 'PrelimAgent': 'small',
                          'Reckless': 'small', 'CostPlus100': 'small', 'default': 'large'},
    'onesmall_rival': {'CostPlus130': 'small', 'default': 'large'},
    'all_small': {'default': 'small'},
    'all_medium': {'default': 'medium'},
    'all_large': {'default': 'large'},
}


def load_class(path, module_name, class_name='Company1'):
    sys.path.insert(0, str(Path(path).parent))
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return getattr(module, class_name)


def renamed(cls, name):
    """Subclass with a unique class name.

    MABLE registers company classes by __name__, and every team agent file names
    its class Company1. Without unique names, two agents in one game silently
    become the same class.
    """
    return type(name, (cls,), {})


CANDIDATE_INSTANCES = []   # the candidate company object, to export its diagnostics


def timed(cls, timings, name):
    """Uniquely named subclass recording each callback's wall time (60 s limit)."""
    def wrap(name):
        original = getattr(cls, name)

        def method(self, *args, **kwargs):
            if not CANDIDATE_INSTANCES:
                CANDIDATE_INSTANCES.append(self)
            start = time.perf_counter()
            try:
                return original(self, *args, **kwargs)
            finally:
                timings.setdefault(name, []).append(time.perf_counter() - start)
        return method
    return type(name, (cls,), {method: wrap(method) for method in ('pre_inform', 'inform', 'receive')})


RIVAL_BIDS = {}   # repr(trade key) -> {company name: bid}; harness only, no agent can see it


def bid_logged(cls, company):
    """Same agent, but its bids are noted for the analysis."""
    def inform(self, trades, *args, **kwargs):
        from group1 import trade_key
        bids = cls.inform(self, trades, *args, **kwargs)
        for bid in bids or []:
            RIVAL_BIDS.setdefault(repr(trade_key(bid.trade)), {})[company] = bid.amount
        return bids
    return type(cls.__name__, (cls,), {'inform': inform})


def play_game(args):
    """Run one game in this process and write result.json into args.game_dir."""
    import random
    import numpy as np
    from loguru import logger
    from mable.examples import environment, fleets
    sys.path.insert(0, str(REPO / 'evaluation'))
    import field_agents

    game_dir = Path(args.game_dir).resolve()
    game_dir.mkdir(parents=True, exist_ok=True)
    for name in RESOURCE_FILES:
        link = game_dir / name
        if not link.exists():
            link.symlink_to(REPO / 'mable_resources' / name)
    os.chdir(game_dir)
    logger.remove()
    logger.add(game_dir / 'mable.log', level='WARNING')
    random.seed(args.seed)
    np.random.seed(args.seed)

    builder = environment.get_specification_builder(
        environment_files_path=str(REPO), trades_per_occurrence=args.trades, num_auctions=12)
    builder.add_random_specifications(seed=args.seed)

    timings = {}
    candidate = timed(load_class(CANDIDATES[args.candidate], f'candidate_{args.candidate}'), timings,
                      f'Candidate_{args.candidate}')
    prelim_opponent = renamed(load_class(CANDIDATES['prelim'], 'opponent_prelim'), 'PrelimOpponent')
    final_like = args.field.startswith('final')
    layout = final_layout(args.scenario, args.seed, args.field) if final_like else SCENARIOS[args.scenario]
    trimmed = load_class(CANDIDATES['trimmed'], 'opponent_trimmed') if final_like else None

    def fleet(name):
        suezmax, aframax, vlcc = FLEET_SHIPS[layout.get(name, layout['default'])]
        return fleets.mixed_fleet(num_suezmax=suezmax, num_aframax=aframax, num_vlcc=vlcc)

    def add(cls, name):
        builder.add_company(cls.Data(cls, fleet(name), name))

    add(candidate, 'Company1')
    unique = final_like   # several agents of one kind: every class needs its own name
    for name, kind in FIELDS[args.field]:
        if kind == 'reserve':
            cls = field_agents.ReserveAgent
        elif kind == 'prelim':
            cls = prelim_opponent
        elif kind == 'under':
            cls = type('Under', (prelim_opponent,), {'learn_opponents': False})
        elif kind == 'pro':
            cls = trimmed
        elif isinstance(kind, str) and kind.startswith('markup'):
            cls = markup_agent(trimmed, float(kind[len('markup'):]))
        elif kind == 'reckless':
            cls = field_agents.RecklessAgent
        elif kind == 'short1.4':
            cls = field_agents.cost_plus_agent(1.4, shortest_first=True)
        else:
            cls = field_agents.cost_plus_agent(kind)
        cls = renamed(cls, f'{name}Agent') if unique else cls
        add(bid_logged(cls, name) if args.candidate.startswith('eval_') else cls, name)

    info = {'scenario': args.scenario, 'seed': args.seed, 'trades': args.trades, 'candidate': args.candidate,
            'field': args.field}
    sim = environment.generate_simulation(builder, output_directory=str(game_dir),
                                          global_agent_timeout=60, info=info)
    started = time.perf_counter()
    sim.run()
    wall = time.perf_counter() - started

    metrics_file = sorted(glob.glob(str(game_dir / 'metrics_competition_*.json')))[-1]
    extras = {}
    if CANDIDATE_INSTANCES:
        agent = CANDIDATE_INSTANCES[0]
        extras['candidate_diagnostics'] = dict(getattr(agent, 'diagnostics', {}))
        if hasattr(agent, 'belief_trace'):
            extras['belief_trace'] = agent.belief_trace
        if hasattr(agent, 'trade_log'):
            for month in agent.trade_log:
                for row in month['trades']:
                    row['rival_bids'] = {n: round(b, 1) for n, b in RIVAL_BIDS.get(row.pop('key'), {}).items()}
            (game_dir / 'trades.json').write_text(json.dumps(agent.trade_log))
    result = dict(info, **extras, wall_seconds=round(wall, 1), companies=summarise_metrics(metrics_file),
                  candidate_call_seconds={name: {'calls': len(v), 'max': round(max(v), 2),
                                                 'total': round(sum(v), 1)}
                                          for name, v in timings.items()})
    (game_dir / 'result.json').write_text(json.dumps(result, indent=2))


def summarise_metrics(path):
    data = json.load(open(path))
    outcomes = data['global_metrics']['auction_outcomes']
    rows = {}
    for key, name in data['company_names'].items():
        won = [x for auction in outcomes for x in auction.get(key, [])]
        payments = sum(x['payment'] for x in won)
        fuel = data['company_metrics'].get(key, {}).get('fuel_cost', 0)
        penalty = data['global_metrics']['penalty'].get(key, 0)
        rows[name] = {'income': payments - fuel - penalty, 'payments': payments, 'fuel': fuel,
                      'penalty': penalty, 'won': len(won),
                      'undelivered': sum(1 for x in won if not x.get('fulfilled', True)),
                      'paid_reserve': sum(1 for x in won if abs(x['payment'] - 10_000) < 1e-6)}
    ranked = sorted(rows, key=lambda n: -rows[n]['income'])
    for position, name in enumerate(ranked, 1):
        rows[name]['rank'] = position
    return rows


def game_id(candidate, scenario, seed, trades):
    return f'{candidate}__{scenario}__s{seed}__t{trades}'


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(c, sc, s, t) for t in args.trades for sc in args.scenarios for s in args.seeds for c in args.candidates]
    todo = [job for job in jobs if not (out / game_id(*job) / 'result.json').exists()]
    print(f'{len(jobs)} games, {len(jobs) - len(todo)} already done, running {len(todo)} '
          f'with {args.workers} workers', flush=True)

    def launch(job):
        candidate, scenario, seed, trades = job
        game_dir = out / game_id(*job)
        game_dir.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, __file__, 'game', '--game-dir', str(game_dir), '--candidate', candidate,
                   '--scenario', scenario, '--seed', str(seed), '--trades', str(trades), '--field', args.field]
        with open(game_dir / 'stdout.log', 'w') as log:
            code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, cwd=REPO)
        return job, code

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for job, code in pool.map(launch, todo):
            status = 'ok' if code == 0 else f'FAILED (exit {code}), see stdout.log'
            print(f'{game_id(*job)}: {status}', flush=True)


def beat_reserve(rows):
    beaten = [m['income'] > z['income'] for _, m, z in rows if z is not None]
    return f'{sum(beaten)}/{len(beaten)}' if beaten else '-'


def compare(args):
    """Game-by-game income of candidate b minus candidate a, on the games both played."""
    results = {}
    for path in glob.glob(str(Path(args.out) / '*' / 'result.json')):
        r = json.load(open(path))
        results[(r['candidate'], r['scenario'], r['seed'], r['trades'])] = r['companies']['Company1']
    games = sorted({k[1:] for k in results if k[0] == args.a} & {k[1:] for k in results if k[0] == args.b})
    if not games:
        print('no games played by both')
        return
    print(f'{args.b} minus {args.a}, on the same {len(games)} games:')
    diffs = []
    for game in games:
        a, b = results[(args.a,) + game], results[(args.b,) + game]
        diffs.append(b['income'] - a['income'])
        print(f'  {game[0]:18} s{game[1]} t{game[2]:<3} income {a["income"]:10,.0f} -> {b["income"]:10,.0f} '
              f'({diffs[-1]:+9,.0f})   won {a["won"]:3} -> {b["won"]:3}')
    print(f'\n{args.b} better in {sum(d > 1 for d in diffs)}, same in {sum(abs(d) <= 1 for d in diffs)}, '
          f'worse in {sum(d < -1 for d in diffs)}; total {sum(diffs):+,.0f}, '
          f'mean {statistics.mean(diffs):+,.0f} per game')


def summary(args):
    results = [json.load(open(p)) for p in glob.glob(str(Path(args.out) / '*' / 'result.json'))]
    if not results:
        print('no results yet')
        return
    by_candidate = {}
    for r in results:
        me = r['companies']['Company1']
        reserve = r['companies'].get('Company0')  # absent in the noreserve/clean fields
        by_candidate.setdefault(r['candidate'], []).append((r, me, reserve))
    n_companies = len(results[0]['companies'])
    print(f'{len(results)} games, {n_companies} companies per game (rank 1 = best)\n')
    print(f'{"candidate":10} {"games":>5} {"avg rank":>8} {"avg income":>11} {"beat Company0":>14} '
          f'{"won/game":>9} {"undelivered":>11} {"max inform s":>12}')
    for name, rows in sorted(by_candidate.items()):
        print(f'{name:10} {len(rows):5} {statistics.mean(m["rank"] for _, m, _ in rows):8.2f} '
              f'{statistics.mean(m["income"] for _, m, _ in rows):11,.0f} '
              f'{beat_reserve(rows):>14} '
              f'{statistics.mean(m["won"] for _, m, _ in rows):9.1f} '
              f'{sum(m["undelivered"] for _, m, _ in rows):11} '
              f'{max(r["candidate_call_seconds"].get("inform", {}).get("max", 0) for r, _, _ in rows):12.1f}')
    print('\nAverage rank by scenario and trades per month:')
    groups = sorted({(r['scenario'], r['trades']) for r in results})
    names = sorted(by_candidate)
    print(f'{"scenario":22} {"trades":>6} ' + ' '.join(f'{n:>10}' for n in names))
    for scenario, trades in groups:
        cells = []
        for name in names:
            ranks = [m['rank'] for r, m, _ in by_candidate[name] if r['scenario'] == scenario and r['trades'] == trades]
            cells.append(f'{statistics.mean(ranks):10.2f}' if ranks else f'{"-":>10}')
        print(f'{scenario:22} {trades:6} ' + ' '.join(cells))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    game = sub.add_parser('game')
    game.add_argument('--game-dir', required=True)
    game.add_argument('--candidate', choices=sorted(CANDIDATES), required=True)
    game.add_argument('--scenario', choices=sorted(SCENARIOS), required=True)
    game.add_argument('--seed', type=int, required=True)
    game.add_argument('--trades', type=int, required=True)
    game.add_argument('--field', choices=sorted(FIELDS), default='standard')
    many = sub.add_parser('run')
    many.add_argument('--out', required=True)
    many.add_argument('--candidates', nargs='+', choices=sorted(CANDIDATES), required=True)
    many.add_argument('--scenarios', nargs='+', choices=sorted(SCENARIOS), required=True)
    many.add_argument('--seeds', nargs='+', type=int, required=True)
    many.add_argument('--trades', nargs='+', type=int, required=True)
    many.add_argument('--workers', type=int, default=4)
    many.add_argument('--field', choices=sorted(FIELDS), default='standard')
    report = sub.add_parser('summary')
    report.add_argument('out')
    pair = sub.add_parser('compare')
    pair.add_argument('out')
    pair.add_argument('a')
    pair.add_argument('b')
    args = parser.parse_args()
    {'game': play_game, 'run': run, 'summary': summary, 'compare': compare}[args.command](args)


if __name__ == '__main__':
    main()
