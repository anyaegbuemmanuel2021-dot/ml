# Anambra #AnambraDecides2017 tweets: categories, sentiment, clustering
# Run from the folder that contains the unzipped repo. Needs: pandas numpy scikit-learn matplotlib
# Change /mnt/user-data/outputs below to any folder you like.
import pandas as pd, numpy as np, re, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score
import glob
f='data/original_tweets.csv'
rows=[l.rstrip('\n').split('\t',5) for l in open(f,encoding='utf-8',errors='ignore')]
df=pd.DataFrame([r for r in rows if len(r)==6],columns=['id','time','kw','loc','name','text'])
df['t']=pd.to_datetime(df.time,format='%a %b %d %H:%M:%S %z %Y',errors='coerce')
df=df.dropna(subset=['t']).drop_duplicates('id')
df['is_rt']=df.text.str.startswith('RT ')
def clean(s):
    s=re.sub(r'https?://\S+','',s); s=re.sub(r'^RT @\w+ :','',s)
    s=re.sub(r'@\w+','',s); s=s.replace('#','')
    s=re.sub(r'[^A-Za-z\s]',' ',s).lower()
    return re.sub(r'\s+',' ',s).strip()
df['clean']=df.text.map(clean)
df=df[df.clean.str.split().str.len()>=3]
# dedupe near-identical (retweets) for clustering
u=df.drop_duplicates('clean').copy()
print('tweets',len(df),'unique texts',len(u))
# ---- rule-based categories ----
cats={
 'Candidate: Obiano (APGA)':r'obiano|apga|willie',
 'Candidate: Oseloka Obaze (PDP)':r'obaze|oseloka|pdp',
 'Candidate: Tony Nwoye (APC)':r'nwoye|\bapc\b|buhari',
 'Candidate: Osita Chidoka (UPP)':r'chidoka|\bupp\b',
 'Candidate: Andy Uba (UPP/other)':r'andy uba|\buba\b',
 'IPOB / Biafra / boycott':r'ipob|biafra|boycott|sit at home|sitathome|nnamdi|kanu',
 'INEC / voting process':r'inec|result|collation|card reader|polling|ballot|accredit|vote buying|rigging|late arrival|materials',
 'Security / police / army':r'police|army|soldier|security|violence|attack|arrest|shot|python dance',
}
for k,p in cats.items(): df[k]=df.clean.str.contains(p)
cat_counts=df[list(cats)].sum().sort_values()
fig,ax=plt.subplots(figsize=(8,4.5)); cat_counts.plot.barh(ax=ax,color='#3b6ea5'); ax.set_title('Tweets by topic/category (a tweet may fall in several)'); plt.tight_layout(); plt.savefig('figures/fig1_categories.png',dpi=130); plt.close()
print(cat_counts)
# ---- simple lexicon sentiment ----
pos=set('good great win won congratulations congrats peace peaceful hope love best proud thanks thank wonderful victory victorious success successful happy free fair credible support progress better'.split())
neg=set('bad fail failed rigging rigged fraud violence attack killed shot fear fake lie lies corrupt corruption boycott problem crisis worst sad shame cheat cheating theft stolen thug thugs intimidation harass suppression late delay delayed stolen'.split())
def sc(s):
    w=s.split(); p=sum(x in pos for x in w); n=sum(x in neg for x in w); return p-n
df['sent']=df.clean.map(sc)
df['sent_label']=np.select([df.sent>0,df.sent<0],['Positive','Negative'],'Neutral')
print(df.sent_label.value_counts(normalize=True).round(3))
# sentiment by category
rows=[]
for k in cats:
    s=df[df[k]]; rows.append((k,len(s),(s.sent_label=='Positive').mean(),(s.sent_label=='Negative').mean()))
sd=pd.DataFrame(rows,columns=['cat','n','pos','neg']).set_index('cat'); print(sd.round(3))
sd[['pos','neg']].plot.barh(figsize=(8,4.5),color=['#2e8b57','#c0392b']); plt.title('Sentiment share by category (lexicon-based)'); plt.tight_layout(); plt.savefig('figures/fig2_sentiment.png',dpi=130); plt.close()
# ---- time series ----
df['hour']=df.t.dt.floor('2h')
ts=df.groupby('hour').size()
ax=ts.plot(figsize=(8,3.5),marker='o'); ax.set_title('Tweet volume over election day (2-hourly, UTC)'); plt.tight_layout(); plt.savefig('figures/fig3_timeline.png',dpi=130); plt.close()
print(ts)
# ---- clustering ----
stop=list(ENGLISH_STOP_WORDS)+['anambradecides','anambraelections','anambradecides2017','anambra','election','elections','state','http','amp','rt','via']
vec=TfidfVectorizer(stop_words=stop,min_df=5,max_df=0.5,ngram_range=(1,2),max_features=8000)
X=vec.fit_transform(u.clean)
svd=TruncatedSVD(60,random_state=0); Z=svd.fit_transform(X); Z/=np.linalg.norm(Z,axis=1,keepdims=True)+1e-9
sil={}
for k in range(4,11):
    km=KMeans(k,n_init=5,random_state=0).fit(Z); sil[k]=silhouette_score(Z,km.labels_,sample_size=4000,random_state=0)
print({k:round(v,3) for k,v in sil.items()})
K=8
km=KMeans(K,n_init=10,random_state=0).fit(Z); u['cluster']=km.labels_
terms=np.array(vec.get_feature_names_out())
cent=np.asarray([np.asarray(X[km.labels_==c].mean(axis=0)).ravel() for c in range(K)])
summary=[]
for c in range(K):
    top=terms[cent[c].argsort()[::-1][:10]]
    ex=u[u.cluster==c].text.head(3).tolist()
    n=(u.cluster==c).sum()
    summary.append((c,n,list(top),ex)); print(c,n,list(top)); [print('   -',e[:140]) for e in ex]
# 2D plot
Z2=TruncatedSVD(2,random_state=1).fit_transform(X)
idx=np.random.RandomState(0).choice(len(u),min(6000,len(u)),replace=False)
plt.figure(figsize=(7,5.5)); plt.scatter(Z2[idx,0],Z2[idx,1],c=u.cluster.values[idx],cmap='tab10',s=6,alpha=.6); plt.title('Tweet clusters (TF-IDF, 2D projection)'); plt.tight_layout(); plt.savefig('figures/fig4_clusters.png',dpi=130); plt.close()
u[['id','t','name','text','cluster']].to_csv('data/clustered_tweets.csv',index=False)
import pickle; pickle.dump(summary,open('summary.pkl','wb'))
print('RT share',df.is_rt.mean(), 'top users'); print(df.name.value_counts().head(5))
