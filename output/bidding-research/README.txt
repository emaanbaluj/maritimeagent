Experimental bidding/opponent-model candidate -- NOT promoted for submission

group1.py exports CompanyLearnedPrices from strategy_agent_joint.py as Company1.
It combines censored-outcome opponent learning with a bounded bid-price grid.
It uses the existing temporary schedule/cost adapter, not teammates' final code.

Three pilot scenarios completed with no failures or penalties, but every win
for this variant was a sole-bidder award. A simple no-model markup strategy
performed almost as well. There is no held-out evidence establishing that this
candidate should replace the existing robust baseline.

See evaluation/BIDDING_MODEL_RESEARCH.txt for methodology, completed evidence,
limitations and the expanded development comparison. The original group1.py
and bidding_agent.py have not been replaced by this experimental export.

Expanded screen completed: 36 cases per policy, all successful. Learned pricing
mean income 43,212.63 versus simple markup 44,323.81, with one versus two penalty
cases. Learning improves prediction accuracy, but the large majority of revenue
still comes from sole-bidder awards. See evaluation/RESEARCH_DECISION.txt.
This export remains experimental and is not promoted for submission.
