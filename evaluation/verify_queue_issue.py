"""Direct before/after removal audit; optional diagnostic-only exact-removal repair."""
import heapq
import json
from pathlib import Path
import sys
from mable.event_management import EventQueue
from diagnose_queue import describe
import mable_adapter


def main():
    request = json.loads(Path(sys.argv[sys.argv.index('--request')+1]).read_text())
    mode = request['case'].get('queue_diagnostic_mode','observe')
    assert mode in ('observe','exact_only','exact_and_heap')
    original = EventQueue.remove
    evidence = []
    def audited(queue,events):
        for event in events if isinstance(events,list) else [events]:
            before = list(queue.queue)
            if mode == 'observe':
                original(queue,event)
            else:
                index = next((i for i,item in enumerate(queue.queue) if item.event == event),None)
                if index is not None:
                    queue.queue.pop(index)
                    if mode == 'exact_and_heap':
                        heapq.heapify(queue.queue)
            remaining_ids = {id(item) for item in queue.queue}
            removed = [item.event for item in before if id(item) not in remaining_ids]
            if any(item != event for item in removed):
                evidence.append({'requested':describe(event),
                                 'observed_removed':[describe(item) for item in removed]})
    EventQueue.remove = audited
    try:
        mable_adapter.main()
    finally:
        EventQueue.remove = original
        Path('verified_queue_removals.json').write_text(json.dumps({'mode':mode,'mismatches':evidence},indent=2))


if __name__ == '__main__':
    main()
