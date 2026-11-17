"""Read-only event-removal audit around the unmodified coursework behaviour.

External diagnostic runner only; never imported by a submitted agent.
"""
import json
import heapq
from pathlib import Path
from mable.event_management import EventItem, EventQueue
import mable_adapter


def describe(event):
    trade = getattr(event, 'trade', None)
    return {'type':type(event).__name__, 'time':event.time,
            'vessel':getattr(getattr(event,'vessel',None),'name',None),
            'trade':trade.to_json() if trade is not None else None}


def main(repair=False):
    original = EventQueue.remove
    mismatches = []
    def audited_remove(queue, events):
        for event in events if isinstance(events,list) else [events]:
            matching = next((item for item in queue.queue if item == EventItem(event.time,event)),None)
            if matching is not None and matching.event != event:
                mismatches.append({'requested':describe(event),'actually_removed':describe(matching.event)})
            if repair:
                # Counterfactual debugging only, not official tournament results.
                index = next((i for i,item in enumerate(queue.queue) if item.event == event),None)
                if index is not None:
                    queue.queue.pop(index)
                    heapq.heapify(queue.queue)
            else:
                original(queue,event)
    EventQueue.remove = audited_remove
    try:
        mable_adapter.main()
    finally:
        EventQueue.remove = original
        Path('queue_removal_audit.json').write_text(json.dumps(mismatches,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
