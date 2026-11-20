"""Build the team's explanatory PDF from checked local evidence.

Requires reportlab; uses a temporary dependency folder when run in this workspace.
The PDF is a technical note, not the final coursework report.
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tmp/pdf-deps'))
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

for name, file in [('Serif', 'times.ttf'), ('SerifBold', 'timesbd.ttf'), ('SerifItalic', 'timesi.ttf')]:
    pdfmetrics.registerFont(TTFont(name, 'C:/Windows/Fonts/' + file))
pdfmetrics.registerFontFamily('Serif', normal='Serif', bold='SerifBold', italic='SerifItalic', boldItalic='SerifBold')
styles = {
    'body': ParagraphStyle('body', fontName='Serif', fontSize=10.5, leading=14, spaceAfter=8, alignment=TA_JUSTIFY),
    'heading': ParagraphStyle('heading', fontName='SerifBold', fontSize=13, leading=17, spaceBefore=10, spaceAfter=8),
    'sub': ParagraphStyle('sub', fontName='SerifBold', fontSize=10.5, leading=14, spaceBefore=5, spaceAfter=5),
    'title': ParagraphStyle('title', fontName='Serif', fontSize=18, leading=22, alignment=TA_CENTER, spaceAfter=14),
    'center': ParagraphStyle('center', fontName='Serif', fontSize=10, leading=14, alignment=TA_CENTER, spaceAfter=12),
    'eq': ParagraphStyle('eq', fontName='Serif', fontSize=11, leading=17, alignment=TA_CENTER, spaceBefore=4, spaceAfter=10),
    'small': ParagraphStyle('small', fontName='Serif', fontSize=9, leading=12, spaceAfter=6),
    'cell': ParagraphStyle('cell', fontName='Serif', fontSize=9.3, leading=12),
}
story = []
def p(text, style='body'):
    story.append(Paragraph(text, styles[style]))
def h(text): p(text, 'heading')
def eq(text, number): p(text + '     (' + str(number) + ')', 'eq')
def table(rows, widths):
    cells = [[Paragraph(str(value), styles['cell']) for value in row] for row in rows]
    t = Table(cells, colWidths=widths, hAlign='CENTER', repeatRows=1)
    t.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'), ('LINEABOVE', (0,0), (-1,0), .6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), .4, colors.black), ('LINEBELOW', (0,-1), (-1,-1), .6, colors.black),
        ('LEFTPADDING', (0,0), (-1,-1), 5), ('RIGHTPADDING', (0,0), (-1,-1), 5),
        ('TOPPADDING', (0,0), (-1,-1), 6), ('BOTTOMPADDING', (0,0), (-1,-1), 6)]))
    story.extend([t, Spacer(1, 10)])
def page(): story.append(PageBreak())

screen = json.loads((ROOT/'results/bidding-model-screen/report.json').read_text())
review = json.loads((ROOT/'results/bidding-model-investigation/review.json').read_text())
synthetic = json.loads((ROOT/'results/synthetic-pricing-v2.json').read_text())
assert len(review['penalty_replays']) == 5
for case in review['penalty_replays']:
    assert case['replays']['counterfactual']['penalty'] == 0
    assert all(c['fulfilled'] for c in case['replays']['counterfactual']['original_failed_contracts'])

# Page 1: match the reference's restrained academic style and explain provenance.
p('Bidding Strategy and Opponent Model', 'title')
p('Design, evidence and integration decisions<br/>20 November 2026', 'center')
h('1  Starting point and scope')
p('This note develops the team proposal <i>Opponent Model</i> (30 October 2026) [1]. '
  'We retain its cost-times-markup model, lognormal bid noise and use of censored auction outcomes. '
  'We extend the model to represent nonparticipation and the coursework simulator\'s sole-bidder '
  'payment rule, then test whether improved predictions lead to better decisions. This is a design '
  'and evidence note, not a claim that we have found the globally optimal agent.')
p('Our responsibility is bidding and opponent modelling. Scheduling determines feasible trades and '
  'vessel assignments; cost estimation supplies monetary quotes. These are teammate interfaces. '
  'The research experiments used temporary scheduling/cost adapters. The integration into '
  '<b>group1.py</b> preserves the existing team methods, so the research income figures below '
  'must not be presented as the performance of the newly integrated agent.')
h('2  What we kept, changed and deferred')
table([
    ['<b>Original proposal [1]</b>', '<b>Our implementation and reason</b>'],
    ['Cost multiplied by a noisy rival markup', 'Kept. It is compact and works with public fleet-based cost estimates.'],
    ['One Gaussian belief over log-markup', 'Replaced by a bounded grid over markup AND participation. Unknown availability should remain uncertain.'],
    ['Exact / upper-bound / lower-bound observations', 'Kept the censored-data principle; replaced individual bound assignments with outcome likelihoods over unknown participants and price setters.'],
    ['Bid true cost; rank jobs by expected profit', 'Retained cost bidding as the default. Tested bounded higher prices because a sole bidder receives its own bid.'],
    ['Gaussian variance inflation and PIT recalibration', 'Used prior-relative forgetting and boundary mixing. Evaluated same-history prediction errors; did not implement the proposed PIT reset rule.'],
], [185, 280])
p('<b>Three-day implementation priority.</b> We favoured a small model, a dependable cost-based '
  'fallback and controlled comparisons. Deep reinforcement learning, detailed reconstruction of '
  'rival schedules, joint bid-vector optimisation and learned future fleet values were deferred. '
  'These omissions limit the strategy; they are not claims that the omitted ideas have no value.')

page()
h('3  Auction mechanics and the bidding objective')
p('The supplied MABLE wheel uses a reverse second-price auction: the lowest submitted bid wins '
  'and, with competition, receives the second-lowest bid. A sole bidder is paid its own bid [2]. '
  'This exception matters. In the standard independent-job setting with a finite competing bid, '
  'bidding true cost is weakly dominant. That conclusion does not automatically extend to an '
  'own-price sole-bidder payment or to cargoes that share constrained vessel schedules.')
p('Let c be our estimated cost, b our bid and M the lowest rival bid. Encode universal rival '
  'abstention as M = ∞. Ignoring exact ties in the continuous model, our profit is:')
eq('π(b, M) = M - c if b &lt; M &lt; ∞;<br/>π(b, ∞) = b - c; otherwise π(b, M) = 0.', 1)
p('For example, if c = 100 and a rival bids 150, bidding either 100 or 125 wins at payment 150 '
  'and profit 50; bidding 200 loses. If nobody else bids, a bid of 100 earns zero estimated '
  'profit while a bid of 200 earns 100. Higher pricing trades competitive wins for sole-bidder margin.')
h('4  Participation-aware opponent model')
p('For rival j and cargo k, ĉ<sub>jk</sub> is a public-information cost proxy, q<sub>j</sub> is '
  'participation probability and μ<sub>j</sub> is effective log-markup. Conditional on participation:')
eq('P(participation) = q<sub>j</sub>,<br/>ln B<sub>jk</sub> = ln ĉ<sub>jk</sub> + μ<sub>j</sub> + ε<sub>jk</sub>, '
   'ε<sub>jk</sub> ~ N(0, σ<super>2</super>).', 2)
p('The effective markup absorbs both rival pricing behaviour and error in our cost proxy. '
  'A high fitted markup is therefore not necessarily evidence that a rival deliberately adds a high margin. '
  'Public capacity incompatibility can establish nonparticipation. Hidden commitments cannot; '
  'unknown or invalid quotes cause an update to be skipped rather than being labelled as absence.')
p('For a positive price x, the unconditional finite-bid CDF is F<sub>j</sub>(x); its derivative '
  'is f<sub>j</sub>(x), and a<sub>j</sub> is the no-bid probability. Φ is the standard normal CDF.')
eq('F<sub>j</sub>(x) = q<sub>j</sub> Φ((ln(x / ĉ<sub>jk</sub>) - μ<sub>j</sub>) / σ),<br/>'
   'a<sub>j</sub> = 1 - q<sub>j</sub>,   S<sub>j</sub>(x) = 1 - F<sub>j</sub>(x).', 3)
p('Assuming independent rivals, the win probability is ∏<sub>j</sub>S<sub>j</sub>(b), including '
  'the probability A = ∏<sub>j</sub>a<sub>j</sub> that all rivals abstain. Unlike a model where '
  'every rival bids, this survival function tends to A, not zero. Consequently the original '
  'unadjusted infinite-tail profit integral cannot be used with abstention: it would count '
  'infinite rival bids as infinite payments. Equation (1) explicitly handles the finite own-bid payment.')

page()
h('5  Learning from what the auction actually reveals')
p('We observe public winners and awarded payments, not every submitted bid. Payment is generally '
  'not the winning bid. Nor does failure to win prove participation. The likelihood therefore '
  'sums over compatible explanations, including unknown participation and price setters. '
  'The expressions below apply to non-tied, positive payments; F and f include participation [3].')
p('<b>No award and we abstained.</b> Every rival must have abstained:', 'sub')
eq('L = ∏<sub>j</sub> a<sub>j</sub>.', 4)
p('<b>We win at payment p &gt; b.</b> A rival sets p and the others bid above p or abstain:', 'sub')
eq('L(p) = ∑<sub>j</sub> f<sub>j</sub>(p) ∏<sub>l ≠ j</sub> [1 - F<sub>l</sub>(p)].', 5)
p('<b>Rival w wins.</b> When we abstain, either another rival sets the second price or w is '
  'the sole bidder. When we bid and p &lt; b, only the competitive term applies:', 'sub')
eq('L(p) = F<sub>w</sub>(p) ∑<sub>j ≠ w</sub> f<sub>j</sub>(p) '
   '∏<sub>l ≠ w,j</sub> [1 - F<sub>l</sub>(p)]<br/>'
   '+ 1{we abstained} f<sub>w</sub>(p) ∏<sub>l ≠ w</sub> a<sub>l</sub>.', 6)
p('If payment equals our own bid, the explanation may involve our bid setting the price, '
  'sole participation or a tie. The implementation conservatively skips these observations. '
  'It also skips duplicate/ambiguous trade identities and impossible or unknown-cost observations. '
  'This sacrifices information, particularly in sparse markets, to avoid confidently learning '
  'from a misidentified observation. Exact rival ties are not fully represented by the continuous model.')
h('6  Posterior representation and forgetting')
p('Each rival has 451 grid states: 41 log-markup points spanning factors 0.25 to 4, and 11 '
  'participation points from 0.05 to 0.95. The prior weights are proportional to '
  'exp[-0.5((μ - 0.1)/0.5)<super>2</super>] q(1-q). We fix σ = 0.35. These are engineering '
  'defaults, not values established by a large hyperparameter search.')
eq('w<sub>t</sub>(μ,q) = Z<sub>t</sub><super>-1</super> w<sub>t-1</sub>(μ,q)<super>0.95</super> '
   'w<sub>0</sub>(μ,q)<super>0.05</super> L<sub>t</sub>(μ,q).', 7)
p('Z<sub>t</sub> normalises the weights. Forgetting is applied once per observed round; cargo likelihood updates follow within that '
  'round. For each rival state, we marginalise the other rivals through their current predictive '
  'distributions. Updates use the same pre-update beliefs for all rivals. This is a factorised '
  'approximation, not an exact joint posterior. If over 25% of mass reaches the markup boundaries, '
  'we mix the posterior equally with its prior. State resets between independent simulations.')

page()
h('7  Turning beliefs into bidding decisions')
p('The research baseline used a blend of standalone and incremental monetary cost estimates, '
  'with weights 0.5, 0.75 and 1.0 screened initially. Bids were nonnegative, no lower than '
  'incremental cost and capped at twice standalone cost. With its idle-vessel restriction, '
  'these two estimates were effectively identical; the screen did not establish a preferred '
  'blend for a full scheduler.')
p('To isolate effects, we first compared cost-priced selection with no model, fixed priors and '
  'updated beliefs. We then tested price search at multipliers 1, 1.25, 1.5 and 2, clipped to '
  'the cost bounds. For each option, 32 sampled rival outcomes estimate expected profit from '
  'Equation (1). Identical random draws are used across candidate prices:')
eq('G<sub>est</sub>(b) = (1/32) ∑<sub>s=1</sub><super>32</super> π(b, M<sub>s</sub>), '
   '   b* = arg max<sub>b in price grid</sub> G<sub>est</sub>(b).', 8)
p('This is bounded approximate search, not global optimisation. A separate simple control bids '
  'twice cost and ranks feasible jobs by quoted margin without an opponent model. It is essential: '
  'otherwise extra revenue from higher sole-bidder prices could be wrongly attributed to learning. '
  'A slower-learning variant and a 5% expected-margin filter were also screened; the filter gave '
  'identical outcomes to price search in the three-case pilot, so no benefit was demonstrated.')
h('8  How we tested the decisions')
p('<b>Mechanics and correctness.</b> Tests cover sole and multiple bidders, ties, abstention, '
  'copied trades, likelihoods, pricing limits and fallback behaviour. Pre-auction cost features '
  'and beliefs are saved before outcomes. Hidden submissions are captured only by the external '
  'evaluator after decisions; they are never passed to the competition agent.')
p('<b>Matched development comparison.</b> Four policies each ran 36 cases: two seed blocks '
  '(4100 and 4101), three auction sizes (20, 50, 140), three fleet rotations (1, 3, 6 vessels), '
  'and two opponent lineups (cost/selective and cost/switching). Each case covered 12 auction '
  'rounds. Company order rotates to reduce systematic tie advantages; scenario/source hashes '
  'check pairing. This makes 144 runs, but only <b>two independent seed blocks</b> [4].')
p('<b>Prediction versus decision quality.</b> On the learned policy\'s own histories, compare '
  'updated beliefs with unchanged initial priors using identical features and bid prices. '
  'A Brier score averages (predicted win probability - observed win)<super>2</super>; lower is '
  'better. Standardised cost-price probes and actual submitted prices are scored separately. '
  'Early/late scores, penalties, rank, income and runtime provide complementary checks.')
p('<b>Why this is not final validation.</b> The scenarios were used during development; '
  '36 rotations are not 36 independent seeds. Opponents are bounded behavioural probes, '
  'not historical winning implementations. Fresh held-out blocks and the reserved insertion '
  'opponent remain necessary before submission selection.')

page()
h('9  Results and what they changed')
rows = [['<b>Research policy</b>', '<b>Mean income</b>', '<b>Mean rank</b>', '<b>Penalty cases</b>']]
for key, label in [('robust','Cost baseline'),('markup_control','Simple markup'),('prices','Fixed-belief pricing'),('learned_prices','Learned-belief pricing')]:
    m = screen['variants'][key]
    rows.append([label, f"{m['mean_income']:,.2f}", f"{m['mean_rank']:.3f}", f"{m['penalty_cases']} / 36"])
table(rows, [185,105,85,90])
p('Income is awarded revenue minus recorded fuel costs and penalties, in simulator monetary '
  'units. All 144 runs completed successfully. Learned pricing improves mean income over '
  'fixed-belief pricing by 6,920.39, but trails simple markup by 1,111.19. It beats the simple '
  'control in 14/36 paired cases and trails it on average in both seed blocks. All three '
  'advanced policies rank first in every case, so this benchmark does not separate their ranking strength.')
cal = screen['variants']['learned_prices']['actual_bid_calibration']['all']
p(f"On {cal['probes']:,} actual-bid observations, win Brier error falls from "
  f"{cal['prior']['win_brier']:.5f} under the same-history prior to {cal['current']['win_brier']:.5f} "
  'under learned beliefs (about 54% lower). Both early and late scores improve. '
  '<b>Learning improves these predictions; this does not establish that its pricing policy is best.</b>')
p('Sole-bidder awards generate 99.89% of simple-markup revenue and 99.35% of learned-pricing '
  'revenue. Learned pricing wins eight competitive contracts; simple markup wins one. These '
  'are gross revenue shares, not cost-attributed profit. The data do not demonstrate that '
  'gains survive substantially stronger competition.')
p('<b>Independent-job diagnostic.</b> Ten seeds, 60 rounds per policy/profile, exact cost 100 '
  'and rival cost proxies isolate pricing from scheduling. Values below are mean profit per round [5].')
synrows = [['<b>Participation profile</b>', '<b>Cost bid</b>', '<b>Fixed pricing</b>', '<b>Learned pricing</b>']]
for key, label in [('competitive','Both rivals always bid'),('sparse','Each rival bids with q = 0.15'),('switching','Competitive, then sparse')]:
    runs = synthetic['profiles'][key]['runs']
    synrows.append([label] + [f"{statistics.mean(r['mean_profit'] for r in runs[name]):.2f}" for name in ('cost_baseline','fixed_prices','learned_prices')])
table(synrows, [205,80,90,90])
p('Learning recovers much of the profit lost by a misspecified fixed pricing prior under '
  'competition, but does not beat the cost bid there. Fixed pricing wins in sparse and switching '
  'profiles. Skipping ambiguous own-bid-price observations is a plausible adaptation limitation; '
  'this experiment does not prove it is the only cause.')
p('<b>Penalty diagnosis.</b> Five penalised policy/case combinations involve the same failed '
  'Singapore-to-Long Beach trade. All reproduce exactly under unmodified behaviour, each with '
  'one wrong-event removal. A separate event-specific removal repair completes that same trade '
  'and eliminates the penalty in every replay [6]. Official results retain the penalties; '
  'the diagnostic repair is not part of the submitted agent.')

page()
h('10  What is now in group1.py')
p('The current integration is self-contained and well commented [7]. The teammate methods '
  '<b>propose_schedules</b> and <b>predict_cost</b> were preserved unchanged, checked by comparing '
  'their parsed syntax trees. Our layer bids only on scheduler-selected work. It does not '
  'reorder plans, replace the route algorithm or claim to optimise joint award exposure.')
table([
    ['<b>Setting</b>', '<b>Behaviour in the integrated agent</b>'],
    ["bidding_policy = 'cost'", 'Default. Bid the supplied monetary cost; update opponent beliefs in shadow mode. Beliefs do not alter bids.'],
    ["bidding_policy = 'markup'", 'Experimental. Bid twice the supplied cost on the same scheduler-selected jobs.'],
    ["bidding_policy = 'learned'", 'Experimental. Use the bounded four-price grid and learned expected profit on the same jobs.'],
], [175,290])
p('If the default scheduler omits a quote, our adapter recovers the assigned vessel from its '
  'returned schedule and calls the existing estimator. Invalid/missing quotes cause abstention; '
  'we removed the arbitrary 1000 fallback. No awards means no schedule change. Pre-auction '
  'snapshots prevent post-award positions contaminating updates. Model work has a 45-second '
  'soft budget; a slow external scheduler cannot be interrupted by that check.')
p('The integrated agent passed 50 tests and two short simulator smoke cases, both with zero '
  'penalties. <b>These are integration checks, not a new profitability study.</b> In particular, '
  'the integrated markup option does not perform the research control\'s margin-based job ranking. '
  'The two implementations must not be treated as experimentally equivalent.')
h('11  Decision and next evidence required')
p('Keep cost-based bidding as the integrated default and retain learned beliefs as a useful '
  'predictor. Keep simple markup as the essential control and learned pricing as the challenger. '
  'Neither advanced policy is promoted. First integrate the final teammate cost/scheduling '
  'interfaces; then freeze candidates and compare fresh held-out seed blocks, including the '
  'reserved insertion opponent. Require reliability, no material penalty regression, supported '
  'ranking improvement, no supported income regression, and gains beyond sole bidding or one '
  'weak opponent. Do not retune against already inspected test seeds.')
h('Sources and reproducible evidence')
for text in [
    '[1] Team proposal, <i>Opponent Model</i>, 30 October 2026. Local reference: .local-context/opponent_model.pdf, sections 1-7.',
    '[2] Coursework-provided MABLE 0.0.13.post3 wheel; auction mechanics checked in evaluation/test_bidding.py. This identifies our local simulator, not a verified tournament-server build.',
    '[3] Research implementation: strategy_agent_joint.py; methodology: evaluation/BIDDING_MODEL_RESEARCH.txt. Research source committed on branch aaryan at 22041cf.',
    '[4] results/bidding-model-screen/report.json; evaluation/RESEARCH_DECISION.txt. Paired breakdowns: results/bidding-model-investigation/review.json.',
    '[5] evaluation/synthetic_pricing.py and results/synthetic-pricing-v2.json. Synthetic profits are separate from the maritime income table.',
    '[6] evaluation/replay_research_penalties.py; evaluation/review_research.py; output/mable-queue-issue/REPORT.txt. Repaired runs are diagnostic only.',
    '[7] group1.py and evaluation/test_group1_integration.py, local integration of 20 November 2026; results/group1-integration-smoke/results.json. Raw result directories remain local, outside Git.'
]: p(text, 'small')

out = ROOT/'output/pdf/bidding_strategy_and_opponent_model.pdf'
out.parent.mkdir(parents=True, exist_ok=True)
def footer(canvas, doc):
    canvas.setFont('Serif', 10)
    canvas.drawCentredString(A4[0]/2, 32, str(doc.page))
doc = SimpleDocTemplate(str(out), pagesize=A4, rightMargin=65, leftMargin=65,
                        topMargin=48, bottomMargin=48, title='Bidding Strategy and Opponent Model',
                        author='Maritime Agent Team', subject='Design decisions, mathematical model and evaluation evidence')
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(out)
