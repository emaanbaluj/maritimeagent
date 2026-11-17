"""External MABLE 0.0.13.post3 adapter; never imported by a submitted agent."""
import argparse
import hashlib
import importlib.util
import importlib.metadata
import json
from pathlib import Path
import random
import sys
import time
import types
import numpy as np

from loguru import logger
import mable
from mable.examples import environment, fleets, companies
from mable.engine import pre_run_place_vessels
from mable.util import JsonAbleEncoder
from mable.cargo_bidding import TradingCompany
from mable.transport_operation import Bid
try:
    from . import prediction_audit
except ImportError:
    import prediction_audit
try:
    from .harness import income_ranks
except ImportError:
    from harness import income_ranks


class BenchmarkCompany(TradingCompany):
    """Original bounded append-only benchmark, not a reproduction of past winners.

    Costs include cargo handling and laden sailing; no claim of full marginal
    costing. Restrict the bid set to control benchmark runtime at large scales.
    """
    policy = 'cost'

    def plan(self, trades):
        schedules, selected = {}, []
        for trade in trades:
            for vessel in self.fleet:
                schedule = schedules.get(vessel, vessel.schedule).copy()
                schedule.add_transportation(trade)
                if schedule.verify_schedule():
                    schedules[vessel] = schedule
                    selected.append((trade, vessel))
                    break
        return schedules, selected

    def inform(self, trades, *args, **kwargs):
        self.round_number = getattr(self, 'round_number', 0) + 1
        candidates = list(trades)
        if self.policy == 'selective':
            candidates.sort(key=lambda t: self.headquarters.get_network_distance(t.origin_port, t.destination_port))
        if self.policy == 'switching' and self.round_number > 6:
            candidates.reverse()
        candidates = candidates[:min(12, 2 * len(self.fleet))]
        _, selected = self.plan(candidates)
        factor = {'cost': 1.05, 'selective': 1.4, 'switching': 1.1 if self.round_number <= 6 else 1.8}[self.policy]
        bids = []
        for trade, vessel in selected:
            handling = vessel.get_loading_time(trade.cargo_type, trade.amount)
            travel = vessel.get_travel_time(self.headquarters.get_network_distance(trade.origin_port, trade.destination_port))
            consumption = (vessel.get_loading_consumption(handling) + vessel.get_unloading_consumption(handling)
                           + vessel.get_laden_consumption(travel, vessel.speed))
            bids.append(Bid(amount=vessel.get_cost(consumption) * factor, trade=trade))
        return bids

    def receive(self, contracts, *args, **kwargs):
        schedules, _ = self.plan([c.trade for c in contracts])
        self.apply_schedules(schedules)


class SelectiveBenchmark(BenchmarkCompany):
    policy = 'selective'


class SwitchingBenchmark(BenchmarkCompany):
    policy = 'switching'


class InsertionBenchmark(BenchmarkCompany):
    """Insert among new jobs on idle vessels; leave existing voyages untouched."""
    def plan(self, trades):
        schedules, selected = {}, []
        deadline = time.monotonic()+35
        for trade in trades:
            for vessel in self.fleet:
                if time.monotonic() >= deadline:
                    return schedules,selected
                # Existing voyages can require uncached coordinate-to-port route
                # searches and reapplying them resets travel accounting. Insertion
                # is still allowed among multiple NEW jobs in this proposal.
                if vessel.has_next_event():
                    continue
                current = schedules.get(vessel,vessel.schedule)
                points = list(current.get_insertion_points())[-3:]
                best = None
                for i,pickup in enumerate(points):
                    for drop in points[i:]:
                        if time.monotonic() >= deadline:
                            return schedules,selected
                        schedule = current.copy()
                        schedule.add_transportation(trade,pickup,drop)
                        if schedule.verify_schedule() and (best is None or schedule.completion_time() < best.completion_time()):
                            best = schedule
                if best is not None:
                    schedules[vessel] = best
                    selected.append((trade,vessel))
                    break
        return schedules,selected


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--request', required=True); p.add_argument('--result', required=True)
    args = p.parse_args()
    request = json.loads(Path(args.request).read_text())
    case = request['case']
    root = Path(__file__).resolve().parents[1]
    errors = []
    logger.remove()
    logger.add(sys.stderr, level='WARNING')
    logger.add(lambda m: errors.append(str(m)), level='WARNING')
    random.seed(case['seed'])
    np.random.seed(case['seed'])
    spec = importlib.util.spec_from_file_location('evaluated_agent', request['agent'])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    cls = getattr(module, request.get('agent_class') or case.get('agent_class', 'Company1'))
    builder = environment.get_specification_builder(
        environment_files_path=str(root), trades_per_occurrence=case['trades_per_auction'],
        num_auctions=case['months']-1)  # First announcement also auctions t=0.
    builder.add_random_specifications(seed=case['seed'])
    assignments = case.get('fleet_assignments', [case['fleet']] * 3)
    fleet = lambda slot: fleets.mixed_fleet(**{'num_' + k: v for k, v in assignments[slot].items()})
    company_specs = [cls.Data(cls, fleet(0), 'Candidate')]
    factors = {'standard': (1.5, 1.4), 'low_markup': (1.05, 1.05), 'high_markup': (2.0, 1.8)}
    a, b = factors[case['opponents']]
    second_opponent = case.get('second_opponent', 'scheduler')
    if second_opponent not in ('scheduler', 'arch_enemy'):
        raise ValueError('unknown second_opponent')
    second_class = companies.TheScheduler if second_opponent == 'scheduler' else companies.MyArchEnemy
    if 'opponent_policies' in case:
        policy_classes = {'cost': BenchmarkCompany, 'selective': SelectiveBenchmark,
                          'switching': SwitchingBenchmark, 'insertion': InsertionBenchmark}
        for slot, policy in enumerate(case['opponent_policies'], start=1):
            rival = policy_classes[policy]
            company_specs.append(rival.Data(rival, fleet(slot), f'Opponent {slot}: {policy}'))
    else:
        for slot, (rival, name, factor) in enumerate(((companies.MyArchEnemy, 'Arch Enemy', a),
                                                     (second_class, 'Second Opponent', b)), start=1):
            company_specs.append(rival.Data(rival, fleet(slot), name, profit_factor=factor))
    for slot in case.get('company_order', [0,1,2]):
        builder.add_company(company_specs[slot])
    sim = environment.generate_simulation(builder, global_agent_timeout=case['callback_timeout_seconds'])
    travel_anomalies = []
    class TravelAudit:
        def notify(self, engine, event, data):
            from mable.event_management import TravelEvent, ArrivalEvent
            if isinstance(event, (TravelEvent, ArrivalEvent)) and event.performed_time() > 0:
                speed = event.distance(engine) / event.performed_time()
                if speed > event.vessel.speed * 1.01:
                    travel_anomalies.append({'company':engine.find_company_for_vessel(event.vessel).name,
                        'vessel':event.vessel.name,'time':event.time,'duration':event.performed_time(),
                        'implied_speed':speed,'nominal_speed':event.vessel.speed})
    sim.register_event_observer(TravelAudit())
    timings, callback_failures, own_payments = [], [], []
    own_bids = {}
    audit_enabled = case.get('prediction_audit',False)
    bids_by_time, frozen_predictions = {}, {}
    def key(trade):
        return (trade.origin_port.name, trade.destination_port.name, trade.amount,
                trade.cargo_type, getattr(trade,'time',None), trade.earliest_pickup,
                trade.latest_pickup, trade.earliest_drop_off, trade.latest_drop_off)
    def wrap(original, name, method):
        def call(instance, *a, **kw):
            started = time.monotonic()
            try:
                if name == 'Candidate' and method == 'receive':
                    for contract in a[0]:
                        bid = own_bids.get(key(contract.trade))
                        own_payments.append({'payment':contract.payment,
                                             'auction_time':sim.world.current_time,'trade_key':key(contract.trade),
                                             'equals_bid':bid is not None and abs(contract.payment-bid) <= 1e-8*max(1,abs(bid))})
                result = original(*a, **kw)
                if audit_enabled and method == 'inform':
                    book = bids_by_time.setdefault(sim.world.current_time,{})
                    for bid in result:
                        book.setdefault(key(bid.trade),[]).append((name,bid.amount))
                    if name == 'Candidate':
                        frozen_predictions[sim.world.current_time] = prediction_audit.freeze(instance)
                if name == 'Candidate' and method == 'inform':
                    own_bids.clear()
                    own_bids.update({key(b.trade):b.amount for b in result})
                return result
            except Exception as exc:
                callback_failures.append({'company':name,'callback':method,'error':repr(exc)})
                raise
            finally:
                timings.append({'company':name,'callback':method,'seconds':time.monotonic()-started})
        return call
    for company in sim.shipping_companies:
        for method in ('pre_inform','inform','receive'):
            original = getattr(company,method)
            setattr(company,method,types.MethodType(wrap(original,company.name,method),company))
    # Materialise exogenous randomness before any candidate callback.
    pre_run_place_vessels(sim)
    if len(sim.shipping.get_trading_times()) != case['months']:
        raise RuntimeError('generated auction count differs from manifest')
    scenario = {'fleet_assignments': assignments,
                'fleets': [[v.location.name for v in c.fleet] for c in sim.shipping_companies],
                'trades': [[t.to_json() for t in sim.shipping.get_trades(time)]
                           for time in sorted(sim.shipping.get_trading_times())]}
    encoded = json.dumps(scenario, cls=JsonAbleEncoder, sort_keys=True)
    Path('scenario.json').write_text(encoded, encoding='utf-8')
    if case['months'] == 1:
        # No future announcement exists to trigger the time-zero auction.
        from mable.competition.generation import AuctionCargoEvent
        sim.world.event_queue.put(AuctionCargoEvent(0))
    sim.run()
    prediction_report, payment_breakdown = None, {}
    if audit_enabled:
        prediction_report = prediction_audit.evaluate(frozen_predictions,bids_by_time,
            {c.name:i for i,c in enumerate(sim.shipping_companies)})
        Path('prediction_audit.json').write_text(json.dumps(prediction_report,allow_nan=False),encoding='utf-8')
        for payment in own_payments:
            submissions = bids_by_time.get(payment['auction_time'],{}).get(payment['trade_key'],[])
            category = prediction_audit.classify(submissions)
            totals = payment_breakdown.setdefault(category,{'contracts':0,'revenue':0})
            totals['contracts'] += 1
            totals['revenue'] += payment['payment']
    Path('callbacks.json').write_text(json.dumps({'timings':timings,'failures':callback_failures}),encoding='utf-8')
    if any('exception' in e.lower() or 'stopped from operating' in e.lower() for e in errors):
        raise RuntimeError('Simulator reported callback exception or timeout; inspect stderr.log')
    files = list(Path('.').glob('metrics_competition_*.json'))
    if len(files) != 1:
        raise RuntimeError('Expected exactly one metrics file')
    data = json.loads(files[0].read_text())
    if len(data['global_metrics'].get('auction_outcomes', [])) != case['months']:
        raise RuntimeError('executed auction count differs from manifest')
    key = next(k for k, name in data['company_names'].items() if name == 'Candidate')
    cost = data['company_metrics'].get(key, {}).get('fuel_cost', 0)
    penalty = data['global_metrics']['penalty'][key]
    contracts = [c for outcome in data['global_metrics']['auction_outcomes'] for c in outcome.get(key, [])]
    revenue = sum(c['payment'] for c in contracts)
    incomes = {}
    for company_key, name in data['company_names'].items():
        company_revenue = sum(c['payment'] for outcome in data['global_metrics']['auction_outcomes']
                              for c in outcome.get(company_key, []))
        incomes[name] = (company_revenue - data['company_metrics'].get(company_key, {}).get('fuel_cost', 0)
                         - data['global_metrics']['penalty'][company_key])
    ranks = income_ranks(incomes)
    result = {'income': revenue - cost - penalty, 'penalty': penalty,
              'audit_sha256':hashlib.sha256(Path(prediction_audit.__file__).read_bytes()).hexdigest(),
              'prediction_summary':prediction_report['summary'] if prediction_report else None,
              'prediction_actual_bid_summary':prediction_report['actual_bid_summary'] if prediction_report else None,
              'payment_breakdown':payment_breakdown,
              'travel_anomalies':travel_anomalies,
              'callback_timings': timings, 'callback_failures':callback_failures,
              'diagnostics':dict(getattr(next(c for c in sim.shipping_companies if c.name == 'Candidate'),'diagnostics',{})),
              'learning_history':getattr(next(c for c in sim.shipping_companies if c.name == 'Candidate'),'learning_history',[]),
              'auction_count':len(data['global_metrics']['auction_outcomes']),
              'own_bid_payment_revenue':sum(p['payment'] for p in own_payments if p['equals_bid']),
              'rank': ranks['Candidate'], 'company_incomes': incomes, 'company_ranks': ranks,
              'completion_rate': sum(bool(c['fulfilled']) for c in contracts) / len(contracts) if contracts else None,
              'cost': cost, 'revenue': revenue, 'contracts': len(contracts),
              'scenario_sha256': hashlib.sha256(encoded.encode()).hexdigest(),
              'simulator_sha256': simulator_fingerprint(),
              'resources_sha256': hashlib.sha256((root / 'mable_resources.zip').read_bytes()).hexdigest(),
              'environment': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}}
    Path(args.result).write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
    # Retain evidence, not six identical archive extractions per simulation.
    # Only clean a harness-owned case directory, never an arbitrary caller cwd.
    case_directory = Path(args.request).resolve().parent
    if Path.cwd().resolve() == case_directory and case_directory.name.startswith('case-'):
        for name in ('ports.csv','precomputed_routes.pickle','routing_graph_world_mask.pkl',
                     'time_transition_distribution.csv','port_cargo_weight_distribution.csv',
                     'port_trade_frequency_distribution.csv'):
            resource = case_directory / name
            if resource.is_file() and resource.resolve().is_relative_to(case_directory):
                resource.unlink()


def simulator_fingerprint():
    """Course and PyPI wheels share a version but have different behaviour."""
    root = Path(mable.__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


if __name__ == '__main__':
    main()
