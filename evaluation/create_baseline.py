"""Create a minimally repaired starter snapshot without changing group1.py."""
from pathlib import Path


root = Path(__file__).resolve().parents[1]
source = (root / 'group1.py').read_text()
source = source.replace('        schedules = {}\n', '        schedules = {}\n        costs = {}\n')
source = source.replace('            costs = {}\n', '')
source = source.replace('self._fleet', 'self.fleet')
source = '\n'.join(line for line in source.splitlines() if 'print("idle"' not in line) + '\n'
destination = root / 'evaluation' / 'baseline.py'
if destination.exists():
    raise FileExistsError(destination)
destination.write_text(source)
