"""Only group1.py is handed in: it must import and build a company on its own (no tests/, docs/ or scripts/)."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from tests.support import REPO


class SubmissionTest(unittest.TestCase):
    def test_group1_imports_alone(self):
        with tempfile.TemporaryDirectory() as directory:
            shutil.copy(os.path.join(REPO, "group1.py"), directory)
            code = ("import group1; c = group1.Company1([], 'Company1'); "
                    "print(type(c._post_auction).__name__, group1.Company1.Data.__name__)")
            # -E ignores PYTHONPATH, so only the copied file (and installed packages) can be imported.
            completed = subprocess.run([sys.executable, "-E", "-c", code], cwd=directory, capture_output=True,
                                       text=True, timeout=120)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("PostAuctionPlanner Data", completed.stdout)


if __name__ == "__main__":
    unittest.main()
