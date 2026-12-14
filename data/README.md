# Data: Reuters-21578, Distribution 1.0

Download the original archive from one of these sources:

- [David D. Lewis - original collection page](https://daviddlewis.com/resources/testcollections/reuters21578/)
- [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/137/reuters+21578+text+categorization+collection)
- [UCI-hosted copy on Hugging Face (direct archive)](https://huggingface.co/datasets/ucirvine/reuters21578/resolve/main/data/reuters21578.tar.gz)

Save the downloaded archive as `data/reuters21578.tar.gz`. Leave it compressed; the parser reads the 22 SGML files directly from the archive.

From the repository root, for example:

```bash
curl -L -o data/reuters21578.tar.gz https://huggingface.co/datasets/ucirvine/reuters21578/resolve/main/data/reuters21578.tar.gz
```

On Windows PowerShell use `curl.exe` instead of `curl` if necessary.

Expected SHA-256 (verified against the original local archive):

```text
3bae43c9b14e387f76a61b6d82bf98a4fb5d3ef99ef7e7075ff2ccbcf59f9d30
```

Reuters retains copyright in the newswire text and annotations. Distribution is permitted for research purposes only; see README.txt inside the original archive for full conditions. Acknowledge the collection and its source when publishing results. The raw archive is intentionally excluded from Git.

The parser uses the ModLewis TRAIN/TEST split, excluding bypass and unused records, and selects the requested topics. Multiple selected topics are expanded into rows carrying the same original document ID; grouped cross-validation prevents those rows from being split across training and validation folds.
