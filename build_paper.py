from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor
import math,json
c=Canvas('Human_Judgment_of_AI.pdf',pagesize=(612,792)); c.setTitle('Choosing a winner and rejecting both answers in Chatbot Arena');c.setAuthor('Independent research project')
ink='#172f42';teal='#006c68';grey='#465e6b'
def t(x,y,s,f='Helvetica',sz=10,col=ink):
 c.setFillColor(HexColor(col));c.setFont(f,sz);c.drawString(x,y,s)
def line(y):
 c.setStrokeColor(HexColor('#cad9dd'));c.line(54,y,558,y)
def page(i,title):
 global y
 t(54,749,'HUMAN JUDGMENT OF AI     /     CHATBOT ARENA', 'Helvetica-Bold',9,teal);t(448,749,'30 DECEMBER 2026','Helvetica',9,grey);line(737)
 line(48);t(54,31,'Exploratory secondary analysis     /     2024 human preference votes','Helvetica',9,grey);t(530,31,f'{i} / 3','Helvetica-Bold',9)
 y=706
 for s in title.split('|'):t(54,y,s,'Times-Bold',25);y-=28
 y+=4
def p(s,sz=11,col=ink):
 global y
 a=Paragraph(s,ParagraphStyle('a',fontName='Helvetica',fontSize=sz,leading=sz*1.46,textColor=HexColor(col)));h=a.wrap(504,700)[1];y-=h;a.drawOn(c,54,y);y-=10
def h(s):
 global y
 y-=17;t(54,y,s,'Helvetica-Bold',13,teal);y-=9
def end():
 print(y);c.showPage()
page(1,'Choosing a winner and rejecting both answers|in Chatbot Arena')
p('When two AI answers compete, what helps predict which one a voter selects? Do the same clues help predict when the voter rejects both? In 46,304 eligible comparisons, adding ten text features to models that already included answer length produced a small gain in predicting the winner and a larger gain in predicting dual rejection.',12)
h('The voting task')
p('Arena voters compared two responses to the same request [1]. They could select A or B, record an ordinary tie, or mark both answers as bad. The June to August 2024 release contained 106,134 votes [2]. Of these, 48,105 were anonymous, single-turn comparisons labeled English that passed the structural checks. Requiring the publisher’s refusal flag to be false excluded 1,801 votes and left 46,304 pairs.')
for i,(label,n) in enumerate([('A won',14047),('B won',14497),('Ordinary tie',8916),('Both bad',8844)]):
 y-=19;t(55,y,label,'Helvetica-Bold',10);c.setFillColor(HexColor(teal if i==3 else '#7396a7'));c.rect(156,y-1,272*n/14500,10,fill=1,stroke=0);t(443,y,f'{n:,}     ({100*n/46304:.1f}%)','Helvetica',10)
y-=17
h('Two outcomes, two models')
p('The winner model used only decisive votes. It compared the answers by subtracting B’s feature values from A’s. The rejection model used every vote, comparing “both bad” with all three alternatives. It used the pair average and absolute difference for each feature, plus prompt length and the publisher’s coding label.')
p('Both models included model identities and an intercept. Beyond log answer length, predictors covered headings, lists, uncertainty phrases, opening preambles, follow-up offers, examples, numbers, fenced code, prompt vocabulary overlap and repeated word pairs. Length used a count of English-style word and number tokens. Repetition measured the fraction of adjacent token pairs left over after counting each distinct pair once. A short answer with no such pairs received a score of zero.')
h('What this analysis adds')
p('Prior Arena work examined how controlling for length and Markdown changes model rankings [3]. This analysis asks how much additional information text features carry for each voting decision. It also tests whether coding-related patterns depend on how a coding request is identified.')
end()
page(2,'How much did the text features help?')
p('The analysis assigned judge identifiers to separate training and test groups. Training used 34,436 votes. Removing 683 test votes whose prompts also appeared in training after whitespace normalization left 11,185 test votes from 5,707 judge identifiers. The split prevents exact overlap on those two measures. Similar prompts and unstable identifiers could still cross groups.')
h('Predictive performance on held-out votes')
for i,row in enumerate([['Outcome','Test votes','Length AUC','Full AUC','Log-loss reduction (95% CI)'],['Winner','6,966','0.6843','0.6876','0.00229 (0.00056 to 0.00418)'],['Both bad','11,185','0.5935','0.6423','0.01044 (0.00654 to 0.01417)']]):
 y-=20
 for x,s in zip([54,137,207,292,361],row):t(x,y,s,'Helvetica-Bold' if not i else 'Helvetica',9.5,teal if not i else ink)
 line(y-6)
y-=16
p('AUC measures how often a model ranks a randomly selected positive case above a negative case. The length model includes baseline controls. Positive log-loss reductions indicate better probability predictions. Intervals use 1,500 paired bootstrap samples of test judge identifiers, conditional on the fitted models.',9.6,grey)
p('The full model improved AUC by 0.0033 for winner selection and 0.0488 for rejection. The two tasks differ in their outcomes, samples and inputs. The size of that gap alone cannot establish that people find one judgment easier.')
h('Which features were associated with the vote?')
p('The estimates below come from the training sample. They use refined markers and model-pair controls. The comparison excludes 4,467 prompts with ambiguous technical cues, leaving 18,419 decisive votes and 29,969 total votes.',10.5)
r=json.load(open('outputs/prompt_step6/results.json'))['specs']
for i,(label,target,term) in enumerate([('Closing offer / win','decisive','offer_terminal'),('Example / both bad','reject','example_prose_mean'),('Repetition / both bad','reject','repeat_prose_mean')]):
 for j,g in enumerate(['noncode','code']):
  d=next(a for a in r[target+'_prompt_vote']['terms'] if a['group']==g and a['term']==term)
  y-=18;f=lambda v:279+101*math.log(v);col=teal if j else '#486588'
  if i==j==0:top=y+7
  t(54,y,label if not j else '','Helvetica-Bold',9.5);t(356,y,['No cue','Code cue'][j],'Helvetica',9,col);t(411,y,'%.3f  (%.3f to %.3f)'%(d['OR'],d['lo'],d['hi']),'Helvetica',9.3,col)
  c.setStrokeColor(HexColor(col));c.setLineWidth(1.5);c.line(f(d['lo']),y+3,f(d['hi']),y+3);c.setFillColor(HexColor(col));c.circle(f(d['OR']),y+3,3,stroke=0,fill=1)
 y-=5
c.setLineWidth(.7);c.setStrokeColor(HexColor(grey));c.setDash(2,2);c.line(279,y,279,top);c.setDash();y-=12;t(268,y,'OR 1','Helvetica',8,grey);y-=10
p('Adjusted odds ratios with approximate 95% intervals on a log scale. The dashed line marks equal odds. Offers compare presence with absence in a competing answer. Examples compare both answers containing a marker with neither. Repetition measures a 10 percentage point increase in the pair average at a fixed gap.',9.5,grey)
end()
page(3,'How much depends on the wording?')
h('Closing offers and coding requests')
p('Answers with a closing phrase such as “let me know” had lower adjusted odds of winning in both groups. The marker had to start in the last quarter of the remaining text after removing fenced code. The prompt classifier looked for syntax, programming terms and action words. A prompt without a detected cue may still concern code. An offer can accompany unfinished work. The vote cannot tell us whether the wording itself mattered.')
p('On identical rows, the ratio of coding to other offer odds ratios was 0.708 (95% interval 0.545 to 0.918) using the publisher label. With a prompt-only classifier it was 0.773 (0.573 to 1.043). The second interval includes equal associations. The evidence for a larger coding penalty is therefore sensitive to task definition. The two estimates were not formally tested against each other.')
h('Examples, repetition and rejection')
p('When both answers used phrases such as “for example,” adjusted rejection odds were roughly half those for pairs with neither marker. The corresponding winner odds ratios were close to one, at 1.008 without a code cue and 0.974 with a cue. Higher repetition was associated with more dual rejection in both groups. Giving equal weight to each judge identifier preserved these directions.')
p('A single AI reviewer inspected 132 selected excerpts with votes hidden. Invitations appeared in 22 of 24 offer-marker positives. Illustrations appeared in 19 of 20 example-marker positives and 13 of 20 selected negatives with alternative phrasing. In a separate 72-prompt review, 19 of 24 explicit coding cues were judged coding requests. The selected excerpts cannot establish population accuracy or agreement between reviewers.')
h('Limits of inference')
p('The exploratory logistic regressions used L2 regularization (C = 1). Association models included shrunk model-pair effects and task interactions. Approximate intervals account for clustering by judge and prompt. The reported interaction intervals are unadjusted for multiple comparisons. The holdout assessed the earlier prediction models only. A prior pilot used this release. No external replication was completed.',10)
p('Voters selected their own requests. Publisher labels can be imperfect. The study measured neither factual correctness nor task completion. These results describe votes in this sample and cannot show that editing a phrase would change a vote.',10)
h('References')
for label,url in [('1. Chiang, W.-L., et al. (2024). Chatbot Arena. ICML, PMLR 235, 8359-8388.','https://proceedings.mlr.press/v235/chiang24b.html'),('2. LMArena. Arena Human Preference 100k. Tang, K., Chiang, W.-L., &amp; Angelopoulos, A. N. (2025). Arena Explorer.','https://huggingface.co/datasets/lmarena-ai/arena-human-preference-100k'),('3. LMSYS (2024). Does style matter? Disentangling style and substance in Chatbot Arena.','https://www.lmsys.org/blog/2024-08-28-style-control/')]:
 p('<link href="'+url+'">'+label+'</link>',9,teal)
end();c.save()
