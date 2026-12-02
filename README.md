BTech Project CSQ301

Efficient algorithms for machine unlearning (theory and implementation).

Knowledge graph of the reading list: https://sandstrompl.github.io/BTP/

- `index.html` — interactive knowledge graph: network view, overlap matrix and possible project directions (add `#matrix` or `#directions` to the URL to open those tabs directly)
- `knowledge-graph/knowledge-graph.json` — merged graph data (papers, concepts, links, citations)
- `knowledge-graph/per-paper/` — detailed notes extracted from each paper
- `papers/` — the papers, in the four folders they were shared in
- `UnLearning/` — implementation work, kept in a separate private repo and included here as a git submodule (clone with `git clone --recurse-submodules`; needs access to the private repo). Team members taking over: start with `UnLearning/HANDOVER.md`
- `.github/workflows/pages.yml` — builds and deploys the GitHub Pages site on every push to `main`, without fetching the private submodule
