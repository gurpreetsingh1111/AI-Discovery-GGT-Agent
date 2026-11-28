# AI-Discovery-GGT-Agent
An auditable, LLM-free autonomous experimentation agent, with a FastAPI dashboard that shows what the agent actually did.

Agent
- Profiles and fingerprints the dataset, then writes a SHA-256 pre-registration (metric, CV design, candidate set) before any treatment is evaluated.
- Runs a control and ranked treatments on the same repeated-CV folds, with paired evidence and Benjamini-Hochberg adjustment.
- Records failures instead of silently retrying them, and ends with a non-vacuous workflow audit.
- No general-purpose LLM or hosted text-generation API is used anywhere.

Gauge-Geometric Transformer (GGT)
- Optional frozen experiment-ranking prior using five seed checkpoints.
- Never retrained and never generates text.
- Falls back to a deterministic uncertainty/entropy selector when checkpoints are absent, and records the fallback in every run. The checkpoints/ folder is intentionally empty.

Dashboard (FastAPI + vanilla JS, works offline)
- Repeated-CV utility, paired-difference forest plot, fold-level scores, selection trace, hypotheses, audit checklist, pre-registration hash and downloadable artifacts.
- Launch new runs on a demo dataset or an uploaded CSV, with live progress.
- Interactive API docs at /api/docs.

Quality
- Refactored from a research notebook into a typed package (see docs/NOTEBOOK_MAP.md).
- pytest suite covering the agent, API, uploads, background jobs and the legacy research engine.

Scope note: a workflow PASS demonstrates that the pipeline executed reproducibly. It is not a scientific-discovery claim; that needs held-out datasets and replication.
