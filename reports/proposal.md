# Research proposal

Can time-local changes in topic co-occurrence and similarities between paper texts improve the ranking of emerging cross-field research connections over established link predictors?

The observations will be OpenAlex articles dated 2005–2025 whose primary venue is one of six fixed computational research journals. The panel spans computational biology, computational neuroscience, network science and computational social science. The query enumerates the returned article records in the panel. Each qualifying edge requires two OpenAlex topics with assignment scores of at least 0.10 on the same article. The comparison of interest concerns different OpenAlex fields. Same-field links provide a comparison group and also supply historical graph structure.

The primary horizon is three years. Chronological validation uses 2019 as its feature cutoff and final evaluation uses 2022. The primary endpoint is average precision on all eligible cross-field pairs. Precision@50 measures the yield at a fixed inspection budget. The comparator for the primary paired test is the conventional method with the highest cross-field validation AP. We will also compare TSDN to the same model with its bridge velocity feature removed. Other horizons, cutoffs, thresholds and segments are sensitivity analyses. No tuning against the final test set is planned.

The proposed signal is change in degree-discounted weighted two-step connectivity between adjacent three-year windows. The testable hypothesis is that a growing set of shared neighbors provides an early signal beyond cumulative topology, topic activity and semantic proximity. A matching ablation removes that signal while retaining the remaining inputs and model architecture. Neither a performance gain nor architectural novelty is assumed.

Older links outside the panel, topic reclassification and retrospective catalog updates can all change what this dataset calls a first observation. The benchmark tests bibliometric prediction inside the panel and labels the historical predictions as retrospective.
