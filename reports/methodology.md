# Definitions and experimental methodology

## Corpus and connection

For an article $w$, let $y(w)$ be its OpenAlex publication year and let $T_q(w)$ be the topics assigned score at least $q$. The primary study uses $q=0.10$. OpenAlex scores estimate main-topic probability, so the threshold is a reproducible proxy for a secondary topic being substantive. The article itself supplies the co-occurrence evidence. Two distinct topic IDs in different OpenAlex fields form a cross-field pair. Same-field pairs supply historical structure and serve as a secondary segment. Shared hierarchy membership creates no edges on its own.

Let $N_t(i)=\sum_{w:y(w)\le t}\mathbf 1[i\in T_q(w)]$. The eligible nodes at cutoff $t$ are $V_t=\{i:N_t(i)\ge5\}$. Write $A_t(i,j)=\sum_{w:y(w)\le t}\mathbf 1[\{i,j\}\subseteq T_q(w)]$. The historical graph is the undirected graph induced by $V_t$ with edges where $A_t(i,j)>0$. The feature graph includes weights when relevant. The candidate set is all unordered pairs in $V_t$ with $A_t(i,j)=0$.

Define $F_{ij}=\min\{y(w):\{i,j\}\subseteq T_q(w)\}$ over the panel, with infinity for no qualifying observation. The outcome for an eligible pair at origin $t$ is $Y_{ij}^{(t,H)}=\mathbf 1[t<F_{ij}\le t+H]$. A zero indicates horizon non-observation in the extracted panel. The outcome records the number of qualifying articles in that horizon as a separate activity measure. When a pair is positive, the first-observed year can be inspected in the dashboard. Source and publication boundaries create left censoring and coverage gaps. No cold-start topics are recommended. Candidate recall measures the fraction of all first pairs in the horizon whose endpoints are already eligible.

## Predictors

The historical graph gives Common Neighbors, Adamic–Adar, Resource Allocation and Preferential Attachment. For the neighbor sets $\Gamma(i)$ and degrees $d_i$, these are respectively $|\Gamma(i)\cap\Gamma(j)|$, $\sum_k 1/\log d_k$, $\sum_k 1/d_k$ over shared neighbors, and $d_i d_j$. Scores tie extensively when evidence is sparse. Lexical topic IDs resolve equal scores at hard budgets, and AP groups ties.

The text baseline is cosine similarity between normalized, assignment-score-weighted sums of document TF–IDF vectors. A separate unigram/bigram vocabulary and IDF are fitted to historical titles and available abstracts at each origin. Missing abstracts yield title-only vectors. This lexical representation captures shared language and has limited synonym and cross-language coverage. It requires no pretrained corpus.

Node2Vec uses an unweighted graph, 8 walks per node of length 12, a context radius of 3, $p=1$, $q=2$, and 24-dimensional learned embeddings. Skip-gram uses five degree-weighted negatives per observation. Cosines feed a logistic classifier fitted on the same historical pair samples as other supervised methods. Isolates have zero embeddings. The tabular logistic, random forest and histogram gradient boosting baselines use the same explicit pair features, including bridge velocity, but no learned neighbor encoder. Random ranks are seeded.

The TSDN graph branch maps each node’s log degree, log weighted strength and constant bias along with their one-hop neighborhood means to a 24-dimensional vector. A small decoder receives the elementwise product and absolute difference of node vectors and the explicit pair inputs. Pair features use symmetric endpoint statistics. The temporal group contains historical counts, recent counts and differences in log counts and degree across windows. For window $W$, let $L_W=\log(1+A_W)$ entrywise and $s_k=\sum_j L_W(k,j)$. The weighted two-step statistic is
$B_W(i,j)=\sum_{k:s_k>0}L_W(i,k)L_W(k,j)/s_k$.
Bridge velocity is $B_{[t-2,t]}(i,j)-B_{[t-5,t-3]}(i,j)$ for the default three-year windows. The temporal-only branch uses changes in graph statistics but receives no cumulative topology or learned neighborhood representation. The no-bridge ablation removes only bridge velocity. The neural variants train with binary cross-entropy and a common epoch budget, with standardization on sampled training rows only.

## Chronology

| Horizon | Validation features | Validation labels | Test features | Test labels |
| --- | --- | --- | --- | --- |
| 1 year | through 2019 | 2020 | through 2022 | 2023 |
| 3 years (primary) | through 2019 | 2020–2022 | through 2022 | 2023–2025 |
| 5 years | through 2015 | 2016–2020 | through 2020 | 2021–2025 |

At each prediction origin $t$, model fitting uses origins $\tau$ from 2010 through $t-H$ with at least one positive. Validation selects the three-year reference baseline by full-universe cross-field AP. Its labels have matured when the 2022 test forecast is fitted. Models are refit with the enlarged mature history. A pair can appear as a negative at early origins, then become positive when its first observation falls in a later horizon. A positive training edge has already appeared by the target cutoff and is automatically excluded from candidates in that panel.

Models train on all positives and up to 15 uniform negatives per positive per origin. Each seed gives all methods the same samples. The controlled evaluation keeps all positives and up to 10 uniform negatives per positive from the same universe at each origin and segment. Candidate selection and score production are blind to the evaluation labels. Scores from three seeds are averaged in fractional-rank space. These are ranking scores. Class undersampling and rank aggregation make probability calibration metrics inapplicable.

## Evaluation

The primary metric is cross-field average precision. Other measurements include trapezoidal PR-AUC, Precision and Recall at 25, 50 and 100, ROC-AUC, reciprocal rank of the first hit and top-budget precision lift over prevalence. AP and trapezoidal PR-AUC use different integration rules. The lower-activity segment contains pairs for which at least one endpoint is at or below the historical first quartile. Both endpoints must be at or above the historical third quartile for the frequent segment.

Pointwise 95% percentile intervals use 500 paired topic bootstrap draws. Each eligible topic is resampled with replacement and an unordered pair receives the product of its endpoint multiplicities. For weighted Precision@50, duplicated pair rows count against the budget. The same weights feed all methods. This is a node-level sensitivity analysis inspired by crossed resampling, conditional on the fitted scores and catalog. It captures some dependence across pairs sharing a topic. It does not capture uncertainty across corpora, test windows or training datasets. [Owen, Annals of Applied Statistics, 2007](https://arxiv.org/abs/0712.1111)

Additional checks use rolling three-year origins at 2018, 2019 and 2020, thresholds 0.05 and 0.20, and removal of the largest journal. A transfer check fits labeled examples on the life-science journals and derives test features and labels from the other three journals. It holds out venues and allows topic identities to recur across panels. The shorter history of some target venues and its different topic mix limit comparisons to the primary panel. Alternative horizons have different validation or test years, so they do not isolate a pure horizon effect.

The baseline chosen on the 2019 validation window appears in the rolling comparison as a shared reference for display. The earlier origins use their own historical inputs and mature labels for fitting. Their overlapping follow-up windows make the rolling values descriptive.
