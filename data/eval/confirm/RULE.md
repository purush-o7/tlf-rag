# Confirmation run: does the tag map help a model that knows nothing about the corpus?

Written 2026-12-08, before any situation, search question or grade in this folder existed.

- **Situations:** 130 new ones, built from anchor passages 61 onward (the first 60 situations used anchors 1-60).
  Anchors 61-205 are attempted; the first 130 that pass the generator's own checks are used.
- **Versions:** generic prompt; generic prompt + tag map (`app/modules/retrieval/questions.py`); plain search for
  reference. Dense search, 30 candidates, rank fusion, rerank against the situation, top 10. Question writing runs 3 times.
- **The one rule:** the map helps if generic + tag map beats generic on nDCG@10 of the final top 10, with a paired
  95% bootstrap interval (over situations, runs averaged) entirely above 0. No more situations are added after looking.
- **Secondary, descriptive only:** nDCG@10 of the merged top 10 before rerank, angles covered, share graded useful.
- **Grading:** Claude, same prompt as before. Passages from all versions are mixed and shuffled, so the grader cannot
  tell which version found them.
