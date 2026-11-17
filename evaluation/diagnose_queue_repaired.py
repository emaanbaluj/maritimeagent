"""COUNTERFACTUAL simulator repair, for root-cause investigation only.

Never use these outputs as coursework competition/selection evidence.
"""
from diagnose_queue import main


if __name__ == '__main__':
    main(repair=True)
