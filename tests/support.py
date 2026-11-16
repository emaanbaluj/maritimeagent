"""Test helpers: duck-typed fakes for the post-auction model and a real-MABLE simulation runner.

Not handed in. Simulations run in a temporary directory because MABLE extracts its resource files and writes
metrics into the current working directory.
"""
import builtins
import contextlib
import glob
import json
import os
import tempfile
from dataclasses import dataclass, field

from loguru import logger
from mable.shipping_market import Contract, TimeWindowTrade

import group1

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Ports on a line; distance = |x1 - x2| (satisfies the triangle inequality).
PORTS = {"A": 0.0, "B": 100.0, "C": 200.0, "D": 300.0, "E": 1000.0}


def trade(origin, destination, amount=10.0, cargo_type="Oil", window=(None, None, None, None)):
    return TimeWindowTrade(origin_port=origin, destination_port=destination, amount=amount,
                           cargo_type=cargo_type, time_window=list(window))


def contract(one_trade, payment=1000.0):
    return Contract(payment=payment, trade=one_trade)


class FakeHeadquarters:
    def __init__(self, now=0.0):
        self.current_time = now

    def get_network_distance(self, one, two):
        return abs(PORTS[one] - PORTS[two])


class FakeSchedule:
    def __init__(self, simple=(), handling=False):
        self._simple = list(simple)
        self._handling = handling

    def get_simple_schedule(self):
        return list(self._simple)

    def get_insertion_points(self):
        if not self._simple:
            return range(1, 2)
        return range(2 if self._handling else 1, len(self._simple) + 2)

    def get_scheduled_trades(self):
        return [one_trade for kind, one_trade in self._simple if kind == "DROP_OFF"]

    def copy(self):
        return FakeSchedule(self._simple, self._handling)


class FakeVessel:
    """Consumption like MABLE's engine: base * speed^power * time; cost = consumption * price.
    As in MABLE's example fleets, idling (0.1/h) is much cheaper than sailing (ballast 0.5/h, laden 1/h)."""

    def __init__(self, name="V", location="A", capacity=100.0, cargo_types=("Oil",), speed=10.0, price=2.0,
                 idle=0.1, laden_base=0.01, ballast_base=0.005, power=2, loading_rate=5.0, loading=3.0,
                 unloading=4.0, schedule=None, journey_log=(), load=None):
        self.name = name
        self.location = location
        self.speed = speed
        self._capacity = {cargo_type: capacity for cargo_type in cargo_types}
        self._load = {cargo_type: 0.0 for cargo_type in cargo_types}
        self._load.update(load or {})
        self._price, self._idle = price, idle
        self._laden_base, self._ballast_base, self._power = laden_base, ballast_base, power
        self._loading_rate, self._loading, self._unloading = loading_rate, loading, unloading
        self._schedule = schedule or FakeSchedule()
        self.journey_log = list(journey_log)

    @property
    def schedule(self):
        return self._schedule.copy()

    def loadable_cargo_types(self):
        return list(self._capacity)

    def current_load(self, cargo_type):
        return self._load[cargo_type]

    def capacity(self, cargo_type):
        return self._capacity[cargo_type]

    def get_cost(self, amount):
        return amount * self._price

    def get_travel_time(self, distance):
        return distance / self.speed

    def get_idle_consumption(self, time):
        return self._idle * time

    def get_laden_consumption(self, time, speed):
        return self._laden_base * pow(speed, self._power) * time

    def get_ballast_consumption(self, time, speed):
        return self._ballast_base * pow(speed, self._power) * time

    def get_loading_time(self, cargo_type, amount):
        return amount / self._loading_rate

    def get_loading_consumption(self, time):
        return self._loading * time

    def get_unloading_consumption(self, time):
        return self._unloading * time


@dataclass
class LogEntry:
    time: float


def ctx(now=0.0):
    return group1.RouteContext(FakeHeadquarters(now), now)


def snapshot(vessels, now=0.0):
    context = ctx(now)
    return [group1.snapshot_vessel(index, vessel, context) for index, vessel in enumerate(vessels)], context


def search(vessels, contracts, now=0.0, settings=None, forecasts=(), forecast_time=None, deadline=float("inf")):
    states, context = snapshot(vessels, now)
    return group1.Search(states, list(contracts), context, settings or group1.PostAuctionSettings(),
                         list(forecasts), forecast_time, deadline)


# ---------------------------------------------------------------------------------------------- real MABLE


@dataclass
class SimulationRun:
    simulation: object
    company: object
    contracts: list
    results: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    @property
    def rejections(self):
        return [w for w in self.warnings if "rejected" in w]


@contextlib.contextmanager
def _quiet_idle_prints():
    # The bidding code (not ours) prints two lines per vessel and trade; keep test output readable.
    original = builtins.print
    builtins.print = lambda *a, **k: None if (a and str(a[0]).startswith("idle")) else original(*a, **k)
    try:
        yield
    finally:
        builtins.print = original


def run_simulation(seed=1, trades_per_auction=5, auctions=6, fleet=(1, 1, 1), competitors=True,
                   timeout=60, company_class=None):
    """Run a full MABLE competition with Company1 (or `company_class`) in a temporary directory."""
    from mable.examples import companies, environment, fleets

    company_class = company_class or group1.Company1
    run_results = []
    original_receive = group1.PostAuctionPlanner.receive

    def recording_receive(planner, company, contracts):
        try:
            original_receive(planner, company, contracts)
        finally:
            if company.name == "Company1" and planner.last_result is not None:
                run_results.append(planner.last_result)

    warnings, errors = [], []
    sink_warning = logger.add(lambda message: warnings.append(str(message)), level="WARNING")
    sink_error = logger.add(lambda message: errors.append(str(message)), level="ERROR")
    previous = os.getcwd()
    with tempfile.TemporaryDirectory() as directory, _quiet_idle_prints():
        os.chdir(directory)
        group1.PostAuctionPlanner.receive = recording_receive
        try:
            builder = environment.get_specification_builder(
                environment_files_path=REPO, trades_per_occurrence=trades_per_auction, num_auctions=auctions)
            builder.add_random_specifications(seed=seed)
            suezmax, aframax, vlcc = fleet
            builder.add_company(company_class.Data(
                company_class, fleets.mixed_fleet(num_suezmax=suezmax, num_aframax=aframax, num_vlcc=vlcc),
                "Company1"))
            if competitors:
                builder.add_company(companies.MyArchEnemy.Data(
                    companies.MyArchEnemy, fleets.mixed_fleet(num_suezmax=1, num_aframax=1, num_vlcc=1),
                    "Arch Enemy Ltd.", profit_factor=1.5))
                builder.add_company(companies.TheScheduler.Data(
                    companies.TheScheduler, fleets.mixed_fleet(num_suezmax=1, num_aframax=1, num_vlcc=1),
                    "The Scheduler LP", profit_factor=1.4))
            simulation = environment.generate_simulation(
                builder, output_directory=".", global_agent_timeout=timeout)
            simulation.run()
            metrics_file = max(glob.glob("metrics_competition_*.json"), key=os.path.getmtime)
            with open(metrics_file) as handle:
                metrics = json.load(handle)
        finally:
            group1.PostAuctionPlanner.receive = original_receive
            os.chdir(previous)
            logger.remove(sink_warning)
            logger.remove(sink_error)
    company = next(c for c in simulation.shipping_companies if c.name == "Company1")
    contracts = simulation.market_authority.contracts_per_company.get(company, [])
    return SimulationRun(simulation, company, contracts, run_results, warnings, errors, metrics)
