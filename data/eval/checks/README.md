# Exploratory checks on the first 60 situations

These led to the confirmation run in `../confirm/`. They were exploratory: the same 60 situations were reused many times.

- `rankings.json`: search depth (30 or 120 candidates) and adding the original query to the merge. Neither helped.
- `plans_*`, `question_lists.json`: questions from the RAG-Fusion prompt, the generic prompt and the generic prompt + tag
  map, and what each found. Compared with the older prompt's questions in `../multifacet/`.
- `qrels.json`: Claude's grades for every passage involved.
