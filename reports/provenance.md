# Data provenance

The corpus contains 15,947 OpenAlex articles in 168 cached API pages. It enumerates the returned core-corpus records with OpenAlex type `article`, dated 2005 through 2025, whose primary source ID appears in the fixed journal panel below. The panel was chosen for computational work spanning the life sciences, network science and social science, with a manageable local corpus. The study uses exhaustive enumeration within those filters and no citation-based sampling. It excludes articles whose only matching venue is a secondary location.

| Journal | OpenAlex source | Articles |
| --- | --- | ---: |
| PLOS Computational Biology | S86033158 | 11,313 |
| Neural Computation | S207023548 | 2,084 |
| Journal of Computational Neuroscience | S27455496 | 949 |
| EPJ Data Science | S2504380752 | 593 |
| Journal of Complex Networks | S2531583244 | 586 |
| Journal of Computational Social Science | S4210196583 | 422 |

The extraction ran on November 14, 2026. It requested at most 100 results per page, sorted by OpenAlex work ID within each year, and verified counts, uniqueness and expected scope. A request cap and pacing limit network use. A free key can be supplied via the environment, and this extraction completed anonymously. No API key is required to replay the raw page cache. The OpenAlex catalog is released under CC0. [API authentication and limits](https://help.openalex.org/api/authentication/) · [Snapshot and license](https://help.openalex.org/access/snapshot/)

The processed corpus has 1,112 missing abstracts (7.0%), and 169 articles list zero references (1.1%). Zero references can reflect missing or unlinked metadata. The processed tables preserve work IDs, titles, year, date, primary source, reconstructed abstracts, counts of recorded references and topic assignments with confidence and field hierarchy. The extraction intentionally omits authors and citation accumulation indicators. Some journals began inside the observation window. The largest venue supplies about 71% of articles, which is evaluated with a venue-exclusion sensitivity check.

The per-page manifest in `data/processed/provenance.json` stores the retrieval timestamps, exact public query and response-body SHA-256 fingerprints. It also binds both processed Parquet files by checksum. The local raw cache is excluded from Git by default. The frozen processed files identified by the manifest enable exact replay when available locally. See the [technical guide](../TECHNICAL.md#rebuild-the-corpus-and-run) for the public release and acquisition routes. A fresh API pull can differ as OpenAlex revises its corpus. Annual and journal-level coverage is exported in `results/coverage.csv`.
