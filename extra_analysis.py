# Extra figures: sentiment over time per party, top words. Run after anambra_analysis.py (from the package folder).
import pandas as pd, numpy as np, re, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
rows=[l.rstrip('\n').split('\t',5) for l in open('data/original_tweets.csv',encoding='utf-8',errors='ignore')]
df=pd.DataFrame([r for r in rows if len(r)==6],columns=['id','time','kw','loc','name','text'])
df['t']=pd.to_datetime(df.time,format='%a %b %d %H:%M:%S %z %Y',errors='coerce'); df=df.dropna(subset=['t']).drop_duplicates('id')
def clean(s):
    s=re.sub(r'https?://\S+','',s); s=re.sub(r'^RT @\w+ :','',s); s=re.sub(r'@\w+','',s).replace('#','')
    return re.sub(r'\s+',' ',re.sub(r'[^A-Za-z\s]',' ',s).lower()).strip()
df['clean']=df.text.map(clean); df=df[df.clean.str.split().str.len()>=3]
pos=set('good great win won congratulations congrats peace peaceful hope love best proud thanks thank wonderful victory victorious success successful happy free fair credible support progress better'.split())
neg=set('bad fail failed rigging rigged fraud violence attack killed shot fear fake lie lies corrupt corruption boycott problem crisis worst sad shame cheat cheating theft stolen thug thugs intimidation harass suppression late delay delayed'.split())
df['sent']=df.clean.map(lambda s: sum(w in pos for w in s.split())-sum(w in neg for w in s.split()))
parties={'APGA / Obiano':r'obiano|apga|willie','PDP / Obaze':r'obaze|oseloka|pdp','APC / Nwoye':r'nwoye|\bapc\b|buhari'}
df['slot']=df.t.dt.floor('2h')
fig,ax=plt.subplots(figsize=(8,4))
for k,p in parties.items():
    s=df[df.clean.str.contains(p)]; g=s.groupby('slot').sent.mean(); g=g[s.groupby('slot').size()>=30]
    ax.plot(g.index,g.values,marker='o',label=k)
ax.axhline(0,color='grey',lw=.8); ax.set_title('Average sentiment score over election day (2-hourly, UTC)'); ax.legend(); plt.tight_layout(); plt.savefig('figures/fig5_party_sentiment_time.png',dpi=130); plt.close()
stop=set(ENGLISH_STOP_WORDS)|{'anambradecides','anambraelections','anambradecides2017','anambra','election','elections','state','amp','rt','nov','th'}
c=Counter(w for s in df.drop_duplicates('clean').clean for w in s.split() if w not in stop and len(w)>2)
top=pd.Series(dict(c.most_common(20))).sort_values()
top.plot.barh(figsize=(7,5),color='#3b6ea5'); plt.title('Top 20 words (distinct tweets, stop words removed)'); plt.tight_layout(); plt.savefig('figures/fig6_top_words.png',dpi=130); plt.close()
print(top.sort_values(ascending=False).to_dict())
# top tweeting locations
loc=df['loc'].str.strip(); loc=loc[~loc.str.lower().isin(['none',''])]
print(loc.str.contains('Nigeria|Lagos|Abuja|Anambra|Enugu|Port Harcourt',case=False).mean().round(3), len(loc)/len(df))
