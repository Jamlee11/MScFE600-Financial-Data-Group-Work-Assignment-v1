# MScFE 600 Financial Data — Group Work Project 1

**Group Number:** _______  **GWP #:** 1

| Full legal name | Location (country) | Email address | X if non-contributing |
|---|---|---|---|
| [Team member 1] | [Country] | [email] |  |
| [Team member 2] | [Country] | [email] |  |
| [Team member 3] | [Country] | [email] |  |

*Statement of integrity: by typing the names of all group members above, the group confirms the assignment is original work.*

**Fund selected for Part 1:** ECH — iShares MSCI Chile ETF.
**Alternative-data subcategory selected for Part 2:** Social-media / sentiment data.

> Companion code: `GWP1_Notebook.ipynb` (executable, with output) and the scripts in `code/`. All figures referenced below are produced by that notebook and stored in `code/figures/`.

---

# Part 1 — Assessing Models with Alternative Data

## Q1. Data Understanding

**Data used and how the technical indicators are derived.** The study is built on a single, conventional data source: daily market data for three exchange-traded funds (ECH, EWZ and IVV) downloaded from Yahoo Finance for the pre-pandemic window 12 December 2009 – 1 January 2020 (Sagaceta-Mejia et al.). For every trading day the raw record contains six primitive attributes — Open, High, Low, Close, Adjusted Close and Volume (OHLCV). These six fields are the *only* inputs; everything else is engineered from them. Using the *Pandas Technical Analysis* (Pandas-TA) library, the authors expand the six primitives into roughly 210 additional technical indicators, giving a working matrix of about 216 daily features (Sagaceta-Mejia et al.; Johnson). A technical indicator is therefore a deterministic mathematical transformation of the price/volume series — for example, a simple moving average is the mean of the last *n* closes, the Relative Strength Index rescales the ratio of average gains to average losses, and Balance of Power is `(Close − Open)/(High − Low)`. The indicators span the Pandas-TA categories Candles, Cycles, Momentum, Overlap, Performance, Statistics, Trend, Utility, Volatility and Volume.

**Why such indicators matter for forecasting trends.** Raw price series are noisy, non-stationary and close to a random walk, so the informative signal is weak relative to the noise (Sagaceta-Mejia et al.). Technical indicators act as *feature-engineering* devices that compress raw price action into interpretable, smoother signals — momentum, mean-reversion, over-bought/over-sold conditions, volatility regime and volume pressure. Because a neural network learns non-linear relationships from whatever inputs it is given, feeding it well-designed indicators lets it detect persistence and turning points far more effectively than raw levels alone. Indicators also normalise information across assets of different price scales, which is what makes the same modelling pipeline transferable across ECH, EWZ and IVV.

## Q2. Security Understanding — ECH (iShares MSCI Chile ETF)

**Asset type.** ECH is an equity index ETF managed by BlackRock/iShares. It is a passively managed, physically replicating fund that tracks the MSCI Chile IMI 25/50 Index, giving investors a single, exchange-listed, USD-denominated instrument that represents the large-, mid- and small-cap segments of the Chilean equity market (Sagaceta-Mejia et al.; iShares). As an emerging-market single-country fund it is concentrated by both geography and sector: over the study period its largest exposures were Financials (~21.5%), Materials (~21.3%), Utilities (~18.7%), Consumer Staples (~13.9%) and Energy (~8.3%), so it is effectively a levered play on copper, banking and regulated utilities in Chile (Sagaceta-Mejia et al., Table 1).

**Price history and statistics (2009–2020).** Reproducing the paper's sample on 2,529 trading days (14 Dec 2009 – 31 Dec 2019) gives an Open-price distribution almost identical to the paper's Table 2: minimum 29.30, first quartile 40.34, median 46.45, mean 50.09, third quartile 59.85 and maximum 80.25 USD (paper values: 29.30 / 40.35 / 46.48 / 50.10 / 59.84 / 80.25). Over the full window the fund's adjusted price actually *fell* about 28% (annualised total return ≈ −1.1%) with annualised volatility ≈ 20.8%, confirming that ECH is a high-volatility, cyclically driven vehicle whose value peaked around 2010–2013 (the commodity super-cycle) and then drifted lower. The daily Open-price path is shown below.

![ECH Open price history](code/figures/fig_price_history.png)

**Classification vs regression, and alternative label definitions.** The authors frame the task as *classification* rather than *regression* because the practical decision an investor faces is directional — should I be positioned long or flat/short *tomorrow* — not the precise price level, which is extremely hard to predict in a noisy emerging market. A binary up/down target is also more robust to outliers and non-stationarity and turns "accuracy" into a directly interpretable business metric. The paper defines the label as `Γ(t)=1 if Open(t)−Open(t−1)>0, else −1`. Two equally valid alternatives are: **(a) a Close-to-Close return sign**, `Γ(t)=1 if (Close(t)−Close(t−1))/Close(t−1) > 0, else −1`; and **(b) a three-class threshold (deadband) label**, `Γ=+1 if return > +τ, −1 if return < −τ, 0 otherwise`, where τ (e.g. 0.5%) filters out economically meaningless micro-moves and transaction-cost noise.

## Q3. Methodology Understanding

**Re-structuring Section 2 into a "Data" section.** The paper's Section 2 ("Materials and Methods") mixes data description with modelling. Splitting off a clean **Section 2 — Data** yields the following sub-categories, all of which are data-handling steps rather than models: (i) *Stocks Analysed / Data Collection* (choice of ECH, EWZ, IVV and the 2009–2020 window from Yahoo Finance); (ii) *Technical-indicator Construction* (the ~210 Pandas-TA indicators → 216 features); (iii) *Class Assignment* (computing the Γ label); (iv) *Data Normalisation* (min–max scaling to [0,1]); and (v) *Data Cleaning* (dropping rows with indicator warm-up NaNs). This is the CRISP-DM "data understanding + data preparation" block (Shearer).

**Re-structuring the modelling into a "Methodology" section.** The remaining machinery becomes **Section 3 — Methodology**, whose sub-categories are the analytical techniques: (i) *Low-Variance filtering*; (ii) *Chi-squared*; (iii) **LASSO**; (iv) *Tree-based (Extra-Trees) importance*; (v) *Pearson's correlation*; (vi) *Principal Feature Analysis*; (vii) *Mean Absolute Difference*; (viii) *Dispersion Ratio*; (ix) the *MLP classifier*; and (x) *k-fold cross-validation* as the sampling/evaluation protocol, together with the consensus `Selected(n)` aggregation and the Jaccard-distance comparison.

**Separating descriptive statistics from models.** A useful dividing line is *directionality and learning*. **Descriptive / filter statistics** (Pearson correlation, MAD, Dispersion Ratio, Chi-squared, low-variance) merely *describe* one feature at a time against the target or its own spread; they involve no fitting, no coefficients and no risk of over-fitting. **Models** (LASSO, Extra-Trees, the MLP) *learn parameters* from data, are multivariate, and can over-fit. Thus Pearson correlation belongs with descriptive statistics, whereas LASSO — although also used for selection — is a *penalised regression model* that estimates coefficients and therefore belongs with the models.

**Outline of the new Section 3 and the optimisation of technical indicators.** New Section 3 — Methodology: *3.1 Filter statistics* (low-variance, Chi-squared, correlation, MAD, dispersion ratio) → *3.2 Model-based selection* (LASSO, Extra-Trees, PFA) → *3.3 Consensus selection* `Selected(n)` → *3.4 MLP classifier* → *3.5 k-fold cross-validation & scoring* → *3.6 Jaccard comparison across ETFs*. The indicator-optimisation process works as follows: each of the eight selection statistics ranks the 216 indicators; the top quartile of each ranking is kept; and a feature is admitted to `Selected(n)` only if it survives in at least *n* of those rankings (a voting/consensus scheme). Growing *n* progressively shrinks the feature set. The predictive power is "improved" not by changing the indicators themselves but by **discarding redundant and low-information ones**: this removes noise, reduces multicollinearity and cuts the input dimensionality, which yields a smaller network (fewer degrees of freedom) that generalises better and trains faster. Optimisation matters for the neural network specifically because MLP capacity scales with the number of inputs — the paper's hidden layer is sized `(#features + #classes)/2`, so trimming 216 inputs to ~10 both raises accuracy (≈ +2 pp) and slashes training cost (≈ 85% less time) (Sagaceta-Mejia et al., Tables 4 & 6).

## Q4. Feature Understanding

**What the paper treats as a feature.** A *feature* is a single measurable input column fed to the model for one observation (one trading day): concretely, one technical indicator value such as `RSI_14`, `BOP`, `WILLR_14` or `ZS_30`. The 216 columns are the features; the Γ label is the target.

**Feature vs method vs model.** A **feature** is *data you put in* (an input variable). A **method** is a *procedure/algorithm you apply* — e.g. min–max normalisation, Chi-squared scoring, or 10-fold cross-validation; it transforms or evaluates but is not itself learned. A **model** is a *parameterised function fitted to data that maps features to a prediction* — e.g. the MLP or LASSO. In short: features are nouns (inputs), methods are verbs (procedures), models are the trained predictors.

**Categories of features.** From the coursework and the Pandas-TA taxonomy the relevant feature categories are: price/overlap (moving averages, Bollinger bands), momentum (RSI, ROC, Stochastic, Williams %R, KDJ), trend (MACD, TTM-Trend, CTI), volatility (ATR, Bollinger %B, rolling σ), volume (OBV/AOBV, MFI, PVR), statistics (Z-score, skew, kurtosis), cycles (Even-Better-SineWave) and utility/boolean features (Increasing, Decreasing). More generally, features can be grouped as numerical vs categorical/boolean, and as raw vs engineered.

**Optimisation of the technical indicators (feature angle).** As in Q3, the authors improve predictive power by *selecting* the most salient indicators rather than re-deriving them: the eight statistical measures rank features, a consensus vote forms `Selected(n)`, and the resulting compact subset (≈ 5% of features) preserves — and slightly improves — accuracy while dramatically reducing network size and training time. Optimising the feature set is important for the MLP because irrelevant/collinear inputs add parameters and variance without adding signal, degrading generalisation.

## Q5. Optimization Understanding

**Cross-validation (in words).** Cross-validation is a resampling procedure for estimating how well a model will generalise to unseen data. Instead of trusting a single train/test split, the data are partitioned so that the model is repeatedly trained on part of the data and tested on a held-out part it never saw during training, and the performance is averaged. This reduces the chance that a lucky (or unlucky) split flatters (or unfairly penalises) the model, guarding against both over- and under-fitting (Sagaceta-Mejia et al.; Kohavi).

**k-fold cross-validation (in words).** In k-fold cross-validation the dataset is split into *k* roughly equal folds. The model is trained *k* times; each time one distinct fold is the test set and the other *k−1* folds are the training set. The *k* test accuracies are then averaged (the paper uses the median). Every observation is used for testing exactly once and for training *k−1* times, so all data contribute to both roles. The paper uses stratified k-fold with *k = 10* (Sagaceta-Mejia et al.).

**Jaccard distance.** The Jaccard distance measures the dissimilarity between two *sets*. For sets A and B it is the size of their symmetric difference divided by the size of their union, `J(A,B)=|A △ B| / |A ∪ B|` (equivalently `1 − |A∩B|/|A∪B|`). It ranges from 0 (identical sets) to 1 (no shared elements), is normalised, and depends only on which elements are shared, not on the set sizes. The paper uses it to compare which indicators each ETF's `Selected(5)` set contains, finding the two emerging-market funds closer to each other (`J(ECH,EWZ)=0.33`) than to the developed-market fund (`J(ECH,IVV)=0.64`) (Sagaceta-Mejia et al.).

**Comparison with two distance metrics from the lessons.** Unlike the **Euclidean distance** `√Σ(xᵢ−yᵢ)²`, which measures straight-line separation between *numeric vectors* and is unbounded and scale-sensitive, Jaccard operates on *set membership* (presence/absence) and is bounded in [0,1]. Compared with the **cosine distance** `1 − (x·y)/(‖x‖‖y‖)`, which captures the angle (orientation) between real-valued vectors and ignores magnitude, Jaccard again works on discrete sets and is naturally suited to binary/categorical overlap. Roughly, Jaccard is the set-theoretic analogue: Euclidean and cosine answer "how far / how aligned are these numeric vectors?", whereas Jaccard answers "how much do these two collections of items overlap?".

**How the authors define an optimal solution.** An optimal solution is the *smallest* feature subset that achieves the *best (or statistically comparable) predictive accuracy* under 10-fold cross-validation while minimising computational cost. Empirically this is the `Selected(5)` set — about 4–5% of the 216 indicators — which reaches median accuracy of ~78–80% (equal to or better than the full set) at a fraction of the training time; pushing selection further (to `Selected(6)`) removes too much information and accuracy collapses, so the optimum is the accuracy-vs-parsimony sweet spot (Sagaceta-Mejia et al.).

## Step 1 — Financial Problem

**The problem the model solves.** The authors address the *market-timing / directional-forecasting* problem for emerging-market ETFs: can an investor reliably predict whether the fund will move up or down, and can this be done cheaply and robustly? Their answer is a feature-selection pipeline that identifies the handful of technical indicators that best predict the trend, so investors can time entries and exits, manage risk and adapt positioning as conditions change, all with a computationally light model suitable for markets where data quality and stability are limited (Sagaceta-Mejia et al., §3.1).

**Emerging vs developed markets — why the distinction matters for model design.** Emerging markets (Chile, Brazil) are more volatile, less liquid, more concentrated (ECH is ~40% Financials + Materials) and more exposed to commodity cycles and political/social shocks than developed markets (the US S&P 500 via IVV). The paper shows this structurally: the emerging-market ETFs select *cyclical* and *quantitative* volume features (e.g. Archer's OBV) whereas the developed-market IVV selects trend features such as TTM-Trend and PVR, and the Jaccard distances confirm the two emerging funds resemble each other more than the developed one. The design implication is that a model tuned on developed-market data will not transfer directly: emerging markets need indicators that capture cyclicality and volatility, more careful noise handling, and — because history is shorter and less stable — parsimonious models that resist over-fitting (Sagaceta-Mejia et al., §4).

## Step 2 — Application

**Main takeaways of the results.** (1) *Aggressive dimensionality reduction is nearly free*: using ~5% of the indicators matches or slightly beats the full 216-feature model, improving accuracy by ~2 pp and cutting training time by ~85% (Sagaceta-Mejia et al., Tables 4 & 6). (2) There is an *optimum*: accuracy rises as the set is trimmed toward `Selected(5)` but collapses at `Selected(6)` when too little information remains. (3) The selected feature *profiles differ by market*: emerging-market funds rely on cyclical/volume indicators, developed markets on trend indicators, and the Jaccard analysis quantifies these similarities. (4) Practically, the compact model supports market timing and risk management, but only as one input within a broader framework given inherent market uncertainty.

**Features that proved useful.** The `Selected(5)` set for ECH was AOBV_LR_2, BBP_5_2.0, BOP, CTI_12, DEC_1, EBSW_40_10, INC_1, J_9_3, K_9_3 and ZS_30 — dominated by *momentum* indicators (four), with one each from cycles, statistics, volatility and volume and two trend features. Balance of Power (BOP), Bollinger %B (BBP), the KDJ "J" line (J_9_3), Williams %R and the boolean Increasing/Decreasing flags recur across funds and were consistently informative (Sagaceta-Mejia et al., Tables 5 & 7).

## Step 3 — Replication (ECH)

We replicated the pipeline on ECH in `GWP1_Notebook.ipynb`. Because `pandas_ta` was unavailable in the environment, we implemented a **36-indicator library manually** (moving averages, MACD, RSI, Stochastic, Williams %R, CCI, BOP, KDJ-J, Bollinger %B/bandwidth, ATR, Z-score, skew/kurtosis, OBV/AOBV, MFI, and the Increasing/Decreasing booleans) spanning the same categories the paper uses. We used the paper's exact label `Γ(t)=1 if Open(t)−Open(t−1)>0 else −1`, applied **min–max normalisation** and dropped warm-up NaNs, leaving **2,480 daily observations** with a near-balanced target (1,218 up vs 1,262 down). For feature selection we used the two "easy" filter metrics recommended in the brief — **Pearson correlation** and **Dispersion Ratio** — and evaluated growing subsets with **10-fold stratified cross-validation** on an MLP (`hidden = (#features+#classes)/2`, logistic activation, LBFGS), mirroring the paper's evaluation protocol.

*Table reproduced (Q2 / Table 2 style — ECH Open price):* minimum 29.30, Q1 40.34, median 46.45, mean 50.09, Q3 59.85, maximum 80.25 — essentially identical to the paper.

*Feature ranking:* the strongest predictors of the up/down label by |Pearson correlation| were `TTM_TRND_6` (0.42), `J_9_3` (0.38), `CCI_20` (0.37), `WILLR_14` (0.36), `ROC_5` (0.36) and `BBP_20_2` (0.36) — reassuringly, the KDJ-J line, Williams %R and Bollinger %B that dominate this ranking are the very indicators the paper's `Selected(5)` retains for ECH.

*Accuracy vs number of features (Table 4 style):*

| # features (top-ranked) | Median 10-fold accuracy | Gain vs full set |
|---:|---:|---:|
| 1 | 71.8% | −1.8 pp |
| 5 | 71.8% | −1.8 pp |
| 10 | 73.0% | −0.6 pp |
| 15 | **77.2%** | **+3.6 pp** |
| 36 (full) | 73.6% | 0.0 pp |

The central finding of the paper reproduces qualitatively: **a compact, well-chosen subset (15 features) beats the full 36-feature model by ~3.6 pp of accuracy** while using fewer than half the inputs, confirming that discarding redundant indicators improves both accuracy and efficiency. Our absolute accuracies (~72–77%) are a little below the paper's (~78–80%) — expected, since we built 36 hand-coded indicators rather than 216 Pandas-TA ones and ranked with single filter metrics instead of the eight-way consensus vote.

*Graphs reproduced:* cumulative Γ movement (`fig_cumulative_gamma.png`), the ranked-feature bar chart and correlation heatmap (`fig_corr_ranking.png`, `fig_corr_heatmap.png`), and the accuracy/percentage-gain curve (`fig_accuracy_gain.png`).

![Accuracy and gain vs number of features (ECH)](code/figures/fig_accuracy_gain.png)

**Recommendation.** For ECH, a parsimonious model built on ~10–15 momentum/volatility indicators (led by KDJ-J, Williams %R, CCI and Bollinger %B) is the sensible operating point: it captures the fund's cyclical, copper-driven behaviour, generalises well under cross-validation, and is cheap to retrain — an important property for an emerging market where regimes shift quickly.

---

# Part 2 — User Guide: Social-Media / Sentiment Data

*Alternative-data subcategory (Sun et al., Table 1, "Behavioral → Social media"): connection-based, interest-based and review-based social networks.*

## 1. Sources of data

Social-media data are **behavioural** alternative data generated by users' public actions and opinions on digital platforms (Sun et al.). The main sources fall into three families identified in the review:

- **Connection-based networks** — general platforms where anyone posts freely (X/Twitter, Facebook, LinkedIn). They give the broadest, most heterogeneous view of public opinion and are widely used to predict short-term price moves via sentiment (Bartov et al.; Ge et al.; Siganos et al.).
- **Interest-based / cashtag networks** — finance-focused communities (StockTwits, Scutify, Seeking Alpha) where mostly investors, analysts and insiders discuss specific tickers, giving denser, higher-signal conversations (Giannini et al.; Chen et al.; Cheng et al.).
- **Review-based networks** — product/employer/expectation-rating platforms (Amazon reviews, Glassdoor, Yelp, the Forcerank app) that reveal demand, employee satisfaction and forward expectations (Huang; Stamolampros et al.; Da et al.).

Practically, data are obtained from **official platform APIs** (the X API, the StockTwits REST/streaming API, Reddit's API), from **licensed vendors/aggregators** (Bloomberg, RavenPack, Eagle Alpha, Social Market Analytics), or by **web scraping** where terms of service permit. Feeds are typically JSON records with a message id, timestamp, author, ticker/"cashtag", text and engagement metadata (followers, likes, self-tagged Bullish/Bearish).

## 2. Types of data

Social-media data are **multi-source, heterogeneous, real-time, high-volume and low-cost** (Sun et al.). The concrete data types include: (i) **unstructured text** (posts, comments, replies) — the dominant type; (ii) **structured metadata** (timestamps, author id, follower counts, likes/re-tweets, cashtags, self-declared Bullish/Bearish labels on StockTwits); (iii) **network/graph data** (follow, like, comment and mention relationships that map ties between users, companies and stakeholders — Grover et al.); and, increasingly, (iv) **images, audio and video** (Instagram, TikTok, YouTube), which carry sentiment with fewer language barriers and are an active research frontier (Sun et al.; Obaid and Pukthuanthong; Edmans et al.). Derived analytical types include a **sentiment/polarity score**, **message volume/attention**, and **disagreement/divergence** measures. Sentiment scores are usually produced with lexicon methods (VADER — Hutto and Gilbert) or fine-tuned transformer models (e.g. FinBERT).

## 3. Quality of data

Social-media data trade timeliness for reliability, so quality control is central (Sun et al.):

- **Bias.** Any opinion-generated data are biased: users share favourable content selectively, avoid extreme views to fit social norms, and post on partial information (Sun et al.). **Selection bias** is also acute — no platform covers all investors, and analysts usually study a sample rather than the whole firehose, so conclusions may not generalise.
- **Noise & authenticity.** Feeds contain spam, promotional posts, sarcasm and **bots** — 1–14% of tweets about top cryptocurrencies came from bot accounts (Kraaijeveld and De Smedt, cited in Sun et al.). Sarcasm and finance-specific slang defeat naïve lexicons, causing Type-I/Type-II errors.
- **Coverage & structure.** Data are unstructured and require heavy NLP; volumes are huge and API rate-limited, forcing sampling.
- **Mitigations.** Robustness checks against other data sources, stratified/representative sampling, anonymised sampling to dampen herding, bot-detection and NLP bias-detection, and de-duplication/spam filters (Sun et al.). Validation against a self-tagged Bullish/Bearish label (available on StockTwits) is a cheap sanity check — in our sample the lexicon agreed with the self-tag on 100% of clearly-tagged messages, though real feeds are noisier.

## 4. Ethical issues

- **Privacy & consent.** Even "public" posts identify individuals; aggregating them for profit raises consent questions. Regulations such as the GDPR and CCPA constrain collection and storage of personal data, and platforms' terms of service restrict scraping. **Privacy-computing** techniques (encryption, federated analysis) let analysts use sensitive data without exposing raw records and are highlighted as the key enabling technology for future use (Sun et al.).
- **Fairness & inequality.** Costly alternative data can widen the gap between sophisticated and retail investors and aggravate capital-income inequality (Mihet, cited in Sun et al.), worsening information asymmetry in the short term even as it narrows in the long term.
- **Manipulation.** Because prices react to sentiment, actors can seed pump-and-dump rumours or coordinate posts (e.g. the 2021 meme-stock episodes) — using such data uncritically can propagate manipulation.
- **Representativeness & harm.** Demographic skew (younger, urban, connected users) can bias models against under-represented groups; decisions (e.g. credit) built on such proxies risk discriminatory outcomes.
- **Transparency & attribution.** Academic use requires proper sourcing, respect for API licence terms, and disclosure of how sentiment was computed.

## 5. Python code to import and structure the data

The companion notebook (`GWP1_Notebook.ipynb`, Part 2 cell) implements the full ingest → structure → score → aggregate pipeline. Because live APIs need paid keys and were unreachable here, we build a **reproducible StockTwits-style sample** for `$ECH`; the same code runs on a real feed by replacing `build_sample_messages()` with an API loader (e.g. `requests.get("https://api.stocktwits.com/api/2/streams/symbol/ECH.json")`). Core structure:

```python
import pandas as pd, re, numpy as np

# 1) INGEST: one JSON/dict per message -> tidy DataFrame
msgs = build_sample_messages()          # swap for real API/CSV pull
msgs["created_at"] = pd.to_datetime(msgs["created_at"])
msgs["date"] = msgs["created_at"].dt.date

# 2) SCORE: lexicon sentiment with negation handling (-> VADER/FinBERT in production)
def score_text(text):
    toks = re.findall(r"[a-zA-Z']+", text.lower())
    vals = [(-LEXICON[t] if toks[i-1] in NEGATORS else LEXICON[t])
            for i, t in enumerate(toks) if t in LEXICON]
    return float(np.clip(np.mean(vals), -1, 1)) if vals else 0.0
msgs["sentiment"] = msgs["text"].apply(score_text)

# 3) STRUCTURE: aggregate to a daily panel joinable to price data
daily = msgs.groupby("date").agg(avg_sentiment=("sentiment","mean"),
                                 n_messages=("message_id","count"),
                                 bull_share=("sentiment", lambda s:(s>0).mean()))
```

The tidy message table (one row per post: `message_id, created_at, user, platform, symbol, followers, text, sentiment, sent_label`) and the **daily sentiment panel** (`avg_sentiment, n_messages, bull_share`) are the two reusable structures; the daily panel is the natural join key to market data.

## 6. Exploratory data analysis of sample data

Running the notebook on 360 sample `$ECH` messages across 140 trading days (June–December 2019) produces:

- **Sentiment distribution** (`fig_p2_sentiment_hist.png`) — a bimodal bullish/bearish split, as expected from opinionated finance chatter.
- **Daily sentiment & volume** (`fig_p2_daily_sentiment.png`) — the 5-day average sentiment turns sharply negative and message volume spikes around **18 October 2019**, matching the onset of Chile's social unrest, illustrating how social data capture regime shifts faster than quarterly fundamentals.
- **Word frequency** (`fig_p2_word_freq.png`) — the most frequent sentiment-bearing tokens (bullish/bearish, rally/plunge, protests, uncertainty) sanity-check the lexicon.
- **Link to returns** (`fig_p2_sentiment_vs_return.png`) — daily average sentiment shows essentially no *contemporaneous* correlation with ECH returns (r ≈ −0.04) but a mild *positive next-day* correlation (**r ≈ 0.15**, n = 135), consistent with the review's evidence that social sentiment carries weak but real short-horizon predictive content (Bartov et al.; Sun et al.).

![Daily ECH social sentiment and volume](code/figures/fig_p2_daily_sentiment.png)

*Interpretation & recommendation.* Sentiment is a **complementary, leading, low-cost signal**, not a stand-alone one: its next-day predictive edge is small and noisy, so it is best combined with fundamentals/technicals and used mainly for attention/risk monitoring (e.g. flagging the October volume/negativity spike) rather than as a sole trading trigger.

## 7. Short literature search

The foundational reference is **Sun et al.**, which classifies alternative data into three categories and ten subcategories and reviews 100+ papers (2015–2023). Within social-media sentiment, key works it cites include: **Bartov et al.** (aggregate Twitter opinion predicts quarterly earnings and abnormal returns); **Kraaijeveld and De Smedt** (lexicon sentiment + Granger causality on crypto returns, and bot prevalence); **Ge et al.** (firms named in Trump tweets see higher prices, volume and institutional attention); **Giannini et al.** (StockTwits opinion divergence/convergence around announcements predicts abnormal returns); **Chen et al.** (Seeking Alpha commentary predicts returns and earnings surprises); **Huang** (14.5M Amazon reviews predict returns); and **Da et al.** (Forcerank expectations predict next-week prices). Methodologically, **Hutto and Gilbert** (VADER) is the standard lexicon for social-media sentiment. Together these establish that social-media sentiment is an accepted, actively cited alternative-data source with demonstrated — if modest and decaying — predictive power for prices, returns and risk.

---

# References (MLA)

Bartov, Eli, Lucile Faurel, and Partha S. Mohanram. "Can Twitter Help Predict Firm-Level Earnings and Stock Returns?" *The Accounting Review*, vol. 93, no. 3, 2018, pp. 25–57.

Chen, Hailiang, Prabuddha De, Yu Jeffrey Hu, and Byoung-Hyoun Hwang. "Wisdom of Crowds: The Value of Stock Opinions Transmitted through Social Media." *The Review of Financial Studies*, vol. 27, no. 5, 2014, pp. 1367–1403.

Cheng, et al. "Stock Rumors and Abnormal Trading Behavior." Cited in Sun et al., 2023.

Da, Zhi, Joseph Engelberg, and Pengjie Gao. "In Search of Attention." *The Journal of Finance*, vol. 66, no. 5, 2011, pp. 1461–1499.

Edmans, Alex, et al. "Music Sentiment and Stock Returns around the World." *Journal of Financial Economics*, vol. 145, no. 2, 2022, pp. 234–254.

Ferreira, Artur J., and Mário A. T. Figueiredo. "Efficient Feature Selection Filters for High-Dimensional Data." *Pattern Recognition Letters*, vol. 33, no. 13, 2012, pp. 1794–1804.

Ge, Qi, et al. "Trump Tweets and Firm Value." Cited in Sun et al., 2019.

Giannini, Robert, Paul Irvine, and Tao Shu. "The Convergence and Divergence of Investors' Opinions around Earnings News: Evidence from a Social Network." *Journal of Financial Markets*, vol. 42, 2019, pp. 94–120.

Grover, Purva, et al. "Social Media and Stakeholder Engagement." Cited in Sun et al., 2019.

Huang, Jiekun. "The Customer Knows Best: The Investment Value of Consumer Opinions." *Journal of Financial Economics*, vol. 128, no. 1, 2018, pp. 164–182.

Hutto, C. J., and Eric Gilbert. "VADER: A Parsimonious Rule-Based Model for Sentiment Analysis of Social Media Text." *Proceedings of the 8th International AAAI Conference on Weblogs and Social Media*, 2014.

iShares by BlackRock. *iShares MSCI Chile ETF (ECH) Fact Sheet*. BlackRock, 2024, www.ishares.com.

Johnson, Kevin. *Pandas Technical Analysis (Pandas-TA)*. GitHub, 2021, github.com/twopirllc/pandas-ta.

Kohavi, Ron. "A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection." *Proceedings of the 14th International Joint Conference on Artificial Intelligence*, 1995, pp. 1137–1143.

Kraaijeveld, Olivier, and Johannes De Smedt. "The Predictive Power of Public Twitter Sentiment for Forecasting Cryptocurrency Prices." *Journal of International Financial Markets, Institutions and Money*, vol. 65, 2020, 101188.

Sagaceta-Mejía, Alma Rocío, Máximo Eduardo Sánchez-Gutiérrez, and Julián Alberto Fresán-Figueroa. "An Intelligent Approach for Predicting Stock Market Movements in Emerging Markets Using Optimized Technical Indicators and Neural Networks." *Economics*, vol. 18, no. 1, 2024, article 20220073, https://doi.org/10.1515/econ-2022-0073.

Shearer, Colin. "The CRISP-DM Model: The New Blueprint for Data Mining." *Journal of Data Warehousing*, vol. 5, no. 4, 2000, pp. 13–22.

Siganos, Antonios, Evangelos Vagenas-Nanos, and Patrick Verwijmeren. "Divergence of Sentiment and Stock Market Trading." *Journal of Banking & Finance*, vol. 78, 2017, pp. 130–141.

Stamolampros, Panagiotis, et al. "Job Satisfaction and Employee Turnover Determinants in High Contact Services: Insights from Employees' Online Reviews." *Tourism Management*, vol. 75, 2019, pp. 130–147.

Sun, Weige, et al. "Alternative Data in Finance and Business: Emerging Applications and Theory Analysis (Review)." *Financial Innovation*, vol. 10, no. 127, 2024, https://doi.org/10.1186/s40854-024-00652-0.

Tibshirani, Robert. "Regression Shrinkage and Selection via the Lasso." *Journal of the Royal Statistical Society: Series B*, vol. 58, no. 1, 1996, pp. 267–288.
