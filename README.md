# Scientific Blindspots

When two research topics have never appeared in the same article, can their publication history suggest which pairs will first appear together? Scientific Blindspots tests the idea on past publication records. It ranks pairs using topic relationships, changes over time and similarities in the language researchers use.

## What the study found

- Among **64,497 eligible cross-field pairs** at the 2022 cutoff, 149 gained a first observed link in 2023–2025. The proposed model reached **4.05% average precision**, a measure of ranking quality under rare positives. The validation-selected text-similarity baseline reached **1.84%**.
- The model found **4 of 149** links in its first 50 suggestions, compared with **1** for text similarity. Two other baselines each found **7**. The uncertainty interval for the top-50 advantage over text similarity crossed zero.
- The eligibility rules covered about **41%** of all first cross-field links observed in the panel. The benchmark covers six selected journals and tests a historical cutoff, so its ranking estimates apply to that setup.

## Explore the archived benchmark

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dashboard,test]'
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Saved results open without downloading the article corpus. See the [technical guide](TECHNICAL.md), [results and limitations](reports/results.md), and [leakage audit](reports/leakage_audit.md).

The project code is available under the [MIT License](LICENSE).
