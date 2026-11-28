# Notebook → module map

Source: `notebooks/original_research_notebook.ipynb` (85 cells). Logic of the converted cells is unchanged; what changed is
packaging only (imports made explicit, notebook globals/`print`s/Kaggle paths removed, side-effects moved behind functions).

| Cell(s) | Notebook section | Now lives in |
|---|---|---|
| 3 | `GGT.py` — Gauge-Geometric Transformer | `ggt/model.py` |
| 5 | Real TinyStories training (was commented out) | `training/kaggle_training_reference.py` |
| 6, 10, 13 | Five-checkpoint registry / preflight | `ggt/checkpoints.py` + `settings.py` (paths from `GGT_CHECKPOINT_DIR`) |
| 8 | Config schema, production/research modes | `ggt/config.py` |
| 15 | Frozen five-checkpoint loader + ensemble facade | `ggt/loader.py`, `ggt/brain.py` |
| 42 | `GGTResearchBrain` (GGT affinity ranker) | `ggt/brain.py` |
| 17 / 40 | Hypothesis engine v2 (cell 40 is the duck-typed variant, used here) | `research/hypothesis_engine.py` |
| 19 | Predictions + follow-ups (patch) | `research/hypothesis_predictions.py` |
| 21, 23 | Bayesian selector, formal EIG (patch) | `research/bayesian_selector.py`, `research/information_gain.py` |
| 25, 27, 29 | Experiment, manager, reproducibility (patch) | `research/experiment.py`, `experiment_manager.py`, `reproducibility.py` |
| 31, 33 | Statistical evidence, bootstrap + BH (patch) | `research/statistical_evidence.py`, `statistical_upgrades.py` |
| 35 | Deterministic narrative generator | `research/narrative_report.py` (+ `discovery/narrative.py` for discovery runs) |
| 37, 39 | Autonomous controller, `ResearchAgent` | `research/autonomous_experiment_controller.py`, `research_agent.py` |
| 44, 46, 47 | Catalog, `TrainingRunner`, no-repeat cache | `research/experiment_catalog.py`, `training_runner.py`, `training_cache.py` |
| 50 | Research-integrity protocol + audits | `research/protocol.py` |
| 51 | Runtime wiring (`GGT_BRAIN`, `LIVE_AGENT` globals) | replaced by explicit objects (`ggt/checkpoints.try_load_ggt_brain`) |
| 72 | Project-mode configuration | `discovery/config.py` + `settings.py` |
| 74 | Data loading + deterministic profiling | `discovery/profiling.py` |
| 75 | `LLMFreeDiscoveryScientistAgent` | `discovery/agent.py` |
| 77 | Execute one discovery run | `discovery/runner.py` |
| 56–63, 79 | matplotlib/ipywidgets dashboards, text briefing, Q&A | replaced by the FastAPI dashboard (`dashboard/`) and `discovery/narrative.py` |
| 65, 81 | Kaggle export-to-zip cells | not needed (project is a normal repository) |
