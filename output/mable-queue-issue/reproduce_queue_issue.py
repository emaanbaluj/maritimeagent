"""Standalone diagnostic; no shipping agent, resources, or simulator patch required.

Run: python reproduce_queue_issue.py
Optional: python reproduce_queue_issue.py --wheel path/to/course-provided.whl
Only creates small in-memory queues. Does not change installed MABLE files.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import mable
from mable.event_management import Event, EventItem, EventQueue, IdleEvent
from loguru import logger


def experiment(name, events, target, expected, label=lambda e:e.info, engine=None):
    queue = EventQueue()
    if engine is not None:
        queue.set_engine(engine)
    for event in events:
        queue.put(event)
    queue.remove(target)
    actual = []
    while not queue.empty():
        actual.append(label(queue.get()))
    return {'case':name,'expected_remaining':expected,'actual_remaining':actual,
            'correct':actual == expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wheel')
    args = parser.parse_args()
    logger.remove()
    a,b = Event(10,'A'),Event(10,'B')
    results = [experiment('Distinct events, same time: remove B',[a,b],b,['A']),
               experiment('Reverse insertion order: remove A',[b,a],a,['B']),
               experiment('Remove absent C at same time',[a,b],Event(10,'C'),['A','B'])]
    a,b = Event(10,'A'),Event(20,'B')
    results.append(experiment('Control: different times, remove B',[a,b],b,['A']))
    vessel_a,vessel_b = SimpleNamespace(name='ship A'),SimpleNamespace(name='ship B')
    a,b = IdleEvent(10,vessel_a,'port'),IdleEvent(10,vessel_b,'port')
    results.append(experiment('Actual IdleEvents: remove ship B',[a,b],b,['ship A'],
                             lambda e:e.vessel.name,SimpleNamespace(world=SimpleNamespace(current_time=0))))
    package = Path(mable.__file__).resolve().parent
    output = {'python':sys.version,'mable_version':importlib.metadata.version('mable'),
              'loaded_from_wheel_archive':'.whl' in str(mable.__file__),
              'distinct_events_compare_equal':Event(10,'A') == Event(10,'B'),
              'their_wrappers_compare_equal':EventItem(10,Event(10,'A')) == EventItem(10,Event(10,'B')),
              'checks':results,'bug_reproduced':any(not r['correct'] for r in results)}
    if args.wheel:
        wheel = Path(args.wheel)
        with zipfile.ZipFile(wheel) as archive:
            names = [n for n in archive.namelist() if n.startswith('mable/') and n.endswith('.py')]
            mismatches = [n for n in names if not (package/n[6:]).is_file()
                          or archive.read(n) != (package/n[6:]).read_bytes()]
        output['wheel_verification'] = {'filename':wheel.name,
            'sha256':hashlib.sha256(wheel.read_bytes()).hexdigest(),
            'python_source_files_compared':len(names),'mismatches':mismatches}
    print(json.dumps(output,indent=2))


if __name__ == '__main__':
    main()
