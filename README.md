# #AnambraDecides2017 Tweets: Categories, Sentiment and Clustering

Dataset: Iykeln/Anambra_Governorship_Election_2018_Tweets_Sentiment_Analysis (33,535 tweets from 18 Nov 2017, tab-separated, no header).

## Folder contents
- `Anambra_Tweets_Report.docx`: the written report (objective, dataset, method, results, discussion, limitations, conclusion, references). Fill in your matric number and course code on the cover page.
- `anambra_analysis.ipynb`: notebook version of the analysis
- `code/anambra_analysis.py`: same analysis as a script (run from this folder: `python code/anambra_analysis.py`)
- `data/original_tweets.csv`: the raw dataset
- `data/clustered_tweets.csv`: de-duplicated tweets with their cluster number
- `code/extra_analysis.py`: adds the party-sentiment-over-time and top-words figures (run after the main script)
- `figures/`: fig1 categories, fig2 sentiment, fig3 timeline, fig4 clusters, fig5 party sentiment over time, fig6 top words
- `requirements.txt`

## Method
1. Parsed the file by splitting each line on tabs (the first 6 fields), removed duplicate IDs and bad timestamps.
2. Cleaned the text: removed URLs, retweet prefixes, @mentions, hashtag symbols, punctuation and numbers; lowercased. Dropped tweets under 3 words. 32,838 tweets remained, 5,620 distinct texts.
3. Categories: keyword rules for 5 candidates/parties, IPOB/Biafra/boycott, INEC/voting process, and security. A tweet can fall in several.
4. Sentiment: simple positive/negative word-list score (NLTK/TextBlob were not available). Result: 74% neutral, 13% positive, 12% negative.
5. Clustering: TF-IDF (1-2 word phrases), reduced to 60 dimensions with SVD, then K-Means with K=8, run on distinct texts only so retweets don't dominate.

## Results
- About 75% of tweets are retweets.
- Volume peaked 12:00-14:00 UTC and dropped after 20:00.
- Categories (approx. tweets): IPOB/Biafra/boycott 14,550; INEC/voting 4,700; APC 2,450; APGA/Obiano 2,330; security 1,960; PDP/Obaze 1,090; UPP/Chidoka 240.
- Sentiment: Obiano/APGA tweets were the most positive (27% positive vs 5% negative); APC and IPOB/boycott tweets leaned negative.

| Cluster | Tweets | Theme |
|---|---|---|
| 0 | 357 | Obiano victory, Bianca Ojukwu |
| 1 | 354 | Vote counting, vote buying, "no money no vote" |
| 2 | 606 | Biafra sit-at-home and boycott calls |
| 3 | 281 | General commentary on people boycotting/voting |
| 4 | 419 | Party contest: APC, PDP, APGA, rice and cash sharing |
| 5 | 809 | Mixed general opinion |
| 6 | 405 | IPOB press releases, thanks for the boycott, turnout |
| 7 | 2,389 | News and results updates, polling units |

## Limitations
- Sentiment uses a small hand-made word list, so treat it as indicative. Swap in TextBlob or VADER for a standard tool.
- Cluster separation is weak (silhouette about 0.06), typical for short tweets.
- Category rules are keyword matches, so they are approximate. The "Andy Uba" category had only 3 tweets and is not meaningful.
- Tweets were collected only on election day.
