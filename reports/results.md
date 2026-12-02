# Experimental results

## Primary held-out test

The 2022 cutoff yielded 386 eligible topics and 1,576 historical edges. The full cross-field test pool contained 64,497 previously unconnected pairs, of which 149 had an observed first link in 2023–2025 (0.231% prevalence). The eligibility rule captured 149 of 366 cross-field first links (40.7%) and 215 of 528 first links across both field scopes (40.7%). All ranking comparisons below are conditional on eligibility.

**TSDN reached 4.05% average precision (AP) versus 1.84% for semantic cosine**, the conventional baseline selected on 2019 validation data. TSDN found 4 of the 149 links in its top 50, versus 1 for semantic cosine. Logistic regression and Adamic–Adar each found 7 at the same budget. Logistic regression had 3.84% AP and used the same explicit inputs as TSDN, including bridge velocity.

| Conventional baseline | AP | PR-AUC | Precision@50 | Recall@50 |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.0384 | 0.0368 | 14% | 4.70% |
| Histogram gradient boosting | 0.0287 | 0.0275 | 10% | 3.36% |
| Random forest | 0.0283 | 0.0270 | 8% | 2.68% |
| Resource Allocation | 0.0275 | 0.0266 | 10% | 3.36% |
| Adamic–Adar | 0.0261 | 0.0257 | 14% | 4.70% |
| Semantic cosine (validation-selected) | 0.0184 | 0.0177 | 2% | 0.67% |
| Common Neighbors | 0.0170 | 0.0206 | 6% | 2.01% |
| Node2Vec + logistic regression | 0.0122 | 0.0112 | 6% | 2.01% |
| Preferential Attachment | 0.0074 | 0.0071 | 2% | 0.67% |
| Random ranking | 0.0028 | 0.0027 | 2% | 0.67% |

On the controlled pool with 10 sampled negatives per positive, prevalence rose to 9.09%. TSDN scored 48.47% AP and 68% Precision@50 on that pool. Semantic cosine scored 35.93% AP and 56% Precision@50. The full-pool values estimate the yield of ranking the entire eligible set.

## Ablations

| TSDN inputs | AP | PR-AUC | Precision@50 |
| --- | ---: | ---: | ---: |
| Graph | 0.0297 | 0.0286 | 8% |
| Semantic | 0.0184 | 0.0177 | 2% |
| Temporal | 0.0263 | 0.0243 | 8% |
| Graph + semantic | 0.0322 | 0.0306 | 12% |
| Graph + temporal | 0.0342 | 0.0328 | 6% |
| Semantic + temporal | **0.0438** | **0.0412** | **12%** |
| Full TSDN | 0.0405 | 0.0393 | 8% |
| Full TSDN without bridge velocity | 0.0349 | 0.0325 | 10% |

Semantic plus temporal inputs produced the best AP on the held-out set. That branch still receives recent degree and bridge velocity through the temporal inputs. Its performance suggests that the added cumulative graph features and graph encoder deserve a separate test on another panel or cutoff. These ablations do not isolate the neighbor encoder from the cumulative graph features. With one scalar cosine input, the semantic model produced the same ranking metrics as the explicit cosine baseline.

## Paired uncertainty

The paired topic bootstrap used 500 draws. AP differences are in percentage points. The intervals describe variability under topic resampling at this origin, conditional on the fitted rankings.

| Comparison | AP difference | 95% interval | Precision@50 difference | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| TSDN − validation-selected cosine | +2.21 pp | +0.24 to +6.34 pp | +6 pp | −2.00 to +23.05 pp |
| TSDN − TSDN without bridge velocity | +0.55 pp | −2.00 to +2.35 pp | −2 pp | −14.00 to +14.00 pp |

The individual TSDN runs ranged from 2.92% to 3.73% AP and from 8% to 16% Precision@50. The ensemble reached 4.05% AP and 8% Precision@50. The bridge comparison provides no clear evidence of an incremental improvement. The primary AP interval favors TSDN over the validation-selected cosine at this cutoff, while the top-50 interval spans zero.

## Robustness

| Three-year cutoff | TSDN AP | No-bridge AP | Semantic cosine AP |
| --- | ---: | ---: | ---: |
| 2018 | 3.96% | 4.09% | 3.78% |
| 2019 (validation origin) | 3.46% | 3.51% | 4.63% |
| 2020 | 3.22% | 3.35% | 4.51% |
| 2022 (primary test) | 4.05% | 3.49% | 1.84% |

The AP advantage over cosine reversed across rolling origins. At one year, TSDN reached 1.72% AP and 4% Precision@50, compared with 2.03% and 6% for the no-bridge variant. At five years, TSDN reached 4.45% AP and 8% Precision@50, compared with 5.35% and 12% for logistic regression. The one-, three- and five-year tests cover different periods and base rates.

Within-field TSDN AP was 6.41% versus 7.56% for semantic cosine. Cross-field TSDN AP was 2.84% among lower-activity pairs (50 positives), and 4.36% among higher-activity pairs (22 positives). Their base rates were 0.144% and 0.626%, respectively. Overall, 134 of 149 observed cross-field links appeared on just one article within the horizon, and 15 appeared on two. The outcome is too sparse to draw conclusions here about sustained research activity.

| Single-seed check | Cross-field positives | TSDN AP | No-bridge AP | Logistic AP |
| --- | ---: | ---: | ---: | ---: |
| Topic score ≥ 0.05 | 207 | 2.92% | 3.80% | 3.72% |
| Topic score ≥ 0.20 | 63 | 3.51% | 3.54% | 4.71% |
| Exclude PLOS Computational Biology | 31 | 7.34% | 9.87% | 6.96% |
| Train on life-science journals and score the other three | 14 | 23.32% | 20.75% | 31.52% |

The venue-exclusion and threshold checks redefine the eligible pool and outcome. The transfer test has only 638 cross-field candidates and 14 positives, and its target candidate-generation rule covers only 19 of 177 first links across both field scopes. These checks limit the case for a robust bridge-velocity benefit.

## Limitations

The outcome is first observed co-occurrence within a predefined venue panel after the observation start. Other papers may contain earlier evidence outside its coverage. Choices about source, article type and topic scores shape the network. The current OpenAlex classifier defines both the historical structure and the labels, and 71% of the extracted articles come from one journal. [Temporal leakage audit](leakage_audit.md) · [Data provenance](provenance.md)

There is retrospective evidence of predictive signal in the eligible cross-field pool. The primary comparison favors the combined model over cosine at one cutoff, while simpler models can yield more results at a fixed budget. The bridge-velocity feature and graph encoder have yet to demonstrate reliable added value across settings. [Full metrics](../results/metrics.csv) · [Paired intervals](../results/uncertainty.csv) · [Run manifest](../results/run.json)
