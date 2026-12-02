# Temporal leakage audit

**Evaluation type: retrospective publication-date benchmark using current OpenAlex metadata.**

| Input | Computation and evidence |
| --- | --- |
| Work eligibility | Each extracted record matches the requested year, article type and fixed primary-source panel. Normalization checks agreement between publication year and date. |
| Graph and candidate eligibility | Each cutoff constructs nodes from historical qualified assignments and computes cumulative and both window adjacency matrices using only historical co-occurrences. Candidate generation excludes any historical edge. |
| Labels | First events are computed over the corpus only for labeling and coverage. A label is attached for the configured future window. Training examples require a mature label window ending at or before the target cutoff. |
| Semantic information | TF–IDF is fitted separately on each origin’s historical works. Abstracts absent from the catalog contribute no text. No pretrained embedding, topic descriptions, or present-day citation counts enter the predictor. |
| Citations | The pipeline records availability of references as a data-quality measure. Citation edges, counts, and downstream citation indicators are excluded from every score. If added, both endpoint dates and the date the reference became observable would need auditing. |
| Fitted preprocessing | The supervised scaler uses only the sampled training histories. Node2Vec learns a separate graph embedding at each origin. |
| Sensitivity and outcomes | Reference selection uses validation AP. The primary test horizon, endpoint and comparisons are documented in the proposal. Secondary cutoffs and segments are descriptive. |
| Executable checks | Tests append future records with changed text or taxonomy and assert invariance of historical features. Other tests cover horizon boundaries, cold-start exclusions, thresholding and maturity. Run metadata lists the latest input and label year for every experiment. |

The October 2026 OpenAlex classifier changed the assignment scores on prior works. It can use patterns learned after every cutoff in this study. Similar title and abstract language can therefore predict aspects of the same retrospective annotation policy used to define the labels. Source inclusion, dates, title and abstract coverage may have been revised or backfilled. These changes can affect the apparent year of first connection, field membership, missingness, and the relative value of the semantic and graph predictors. Pretraining was avoided on the benchmark’s text side, but historical availability of the inputs and labels cannot be verified. [OpenAlex aboutness and classifier change](https://help.openalex.org/data/topics/)

A point-in-time benchmark would need archived observations with ingestion or availability dates and a fixed or versioned topic assignment system trained on materials available at the time. A genuinely prospective test would freeze the queried corpus and model first, commit the rankings and evaluation rules, then collect new metadata after the horizon.
