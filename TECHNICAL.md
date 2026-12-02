# Research record and reproduction

The [journal panel](configs/journal_panel.toml) covers six OpenAlex journals and 15,947 article records dated 2005–2025. Article topic assignments define co-occurrences. Eligible cross-field pairs had no prior link and satisfied minimum topic support. The [methodology](reports/methodology.md) details temporal splits, the 2019 validation cutoff, 2022 test cutoff and three-year horizon. The [leakage audit](reports/leakage_audit.md) describes cutoff-specific reconstruction and residual risks from retrospective catalog metadata.

The Temporal Semantic Discovery Network (TSDN) uses historical graph, text and temporal inputs. Baselines include semantic cosine, network heuristics and trained classifiers on explicit inputs. Main measures are average precision and precision/recall at fixed review budgets on the full candidate pool. The sampled pool uses ten negatives per positive and different prevalence. Full-pool results were 4.05% AP for TSDN and 1.84% for semantic cosine. The paired topic bootstrap (500 draws) gave +2.21 percentage points [0.24, 6.34] for AP and +6 points [−2.00, 23.05] for precision at 50. The simpler semantic-plus-temporal variant reached 4.38% AP at this cutoff. Bridge velocity did not show a clear incremental benefit. The results describe one journal panel and conditional historical rankings. [Results](reports/results.md) · [Metrics](results/metrics.csv) · [Intervals](results/uncertainty.csv) · [Literature](reports/literature.md)

## Rebuild the corpus and run

Use Python 3.11+ and a compatible CPU PyTorch installation. With the README environment active:

```sh
python -m pytest -q
blindspots ingest --cache data/raw --data data/processed
blindspots run --data data/processed --output results/replay
BLINDSPOTS_RESULTS=results/replay python -m streamlit run dashboard/app.py
```

A fresh pull can differ as the catalog changes. An OpenAlex API key, if needed, should be set as `OPENALEX_API_KEY`. To replay a previously acquired cache, append `--offline` to ingestion and use the matching cache. The archived [run manifest](results/run.json) and [source manifest](data/processed/provenance.json) record seeds, versions, exact queries and SHA-256 values. The frozen corpus with reconstructed publisher abstracts is held back because redistribution rights for those texts were not established. Exact offline replay therefore requires authorized access to the original inputs. The release includes the ranking tables, bibliographic title evidence and aggregate coverage. OpenAlex releases its own catalog data under CC0. See [provenance](reports/provenance.md), [OpenAlex licenses](https://help.openalex.org/data/licenses/), and [OpenAlex abstract attributes](https://help.openalex.org/data/works/attributes/). The project code is available under the [MIT License](LICENSE).
