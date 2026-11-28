# Frozen GGT "research brain": ranks candidate experiments with a frozen GGT embedding affinity.
# (extracted from notebook cells 42 and 15; logic unchanged)
# The brain never generates text and never updates GGT weights.
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import torch
import torch.nn.functional as F

from .loader import load_frozen_gGT_checkpoint_flexible

class _TextEncoder:
    def __init__(self, tokenizer_path: Optional[str] = None):
        self.tokenizer = None
        if tokenizer_path and Path(tokenizer_path).exists():
            try:
                from tokenizers import Tokenizer
                self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
            except Exception as exc:
                print(f"[GGT BRAIN] tokenizer.json unavailable: {exc}")
    def encode(self, text: str, max_len: int):
        if self.tokenizer is not None:
            ids = self.tokenizer.encode(text).ids[:max_len]
        else:
            ids = list(text.encode('utf-8'))[:max_len]
        return ids or [0]

class GGTResearchBrain:
    def __init__(self, checkpoint_path: str, tokenizer_path: Optional[str] = None, device: str = 'cuda'):
        self.checkpoint_path = str(checkpoint_path)
        self.model, self.config, self.payload = load_frozen_gGT_checkpoint_flexible(checkpoint_path, device=device)
        self.device = next(self.model.parameters()).device
        self.encoder = _TextEncoder(tokenizer_path)
        self.last_state_text = None

    def _embedding(self, text: str) -> torch.Tensor:
        ids = self.encoder.encode(text, self.model.config.max_seq_len)
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        captured = {}
        def hook(_module, _inputs, output):
            captured['hidden'] = output.detach()
        handle = self.model.ln_f.register_forward_hook(hook)
        with torch.no_grad():
            self.model(x, targets=None, compute_curvature=False)
        handle.remove()
        hidden = captured['hidden']
        return F.normalize(hidden.mean(dim=1).squeeze(0).float(), dim=-1)

    def build_state_text(self, hypotheses: Dict, selector_history: List[dict]) -> str:
        parts=['Autonomous scientific research state.']
        for hid,h in hypotheses.items():
            parts.append(
                f"Hypothesis {hid}: status={getattr(h,'status','unknown')}; "
                f"posterior={getattr(h,'posterior_probability',0.5):.3f}; "
                f"uncertainty={getattr(h,'uncertainty',1.0):.3f}; "
                f"description={getattr(h,'description','')}."
            )
        for item in selector_history[-5:]:
            parts.append(f"Past experiment={item.get('experiment_id')}; success={item.get('success')}; p={item.get('p_value')}; effect={item.get('effect_size')}.")
        return ' '.join(parts)

    def candidate_affinity(self, state_text: str, candidate_text: str) -> float:
        state = self._embedding(state_text)
        cand = self._embedding(candidate_text)
        return float(torch.clamp(state @ cand, -1.0, 1.0).item())

    def rank(self, state_text: str, candidates: List, bayes_scores: Dict[str,float], eig_scores: Dict[str,float], ggt_weight: float=0.35):
        affinities={}
        for c in candidates:
            txt=(f"Experiment {c.experiment_id}. Configuration {c.config_name}. "
                 f"Hypothesis {c.hypothesis_id}. Reason: {c.reason}.")
            affinities[c.experiment_id]=self.candidate_affinity(state_text,txt)
        bvals=list(bayes_scores.values()) or [0.0]; evals=list(eig_scores.values()) or [0.0]
        bmin,bmax=min(bvals),max(bvals); emin,emax=min(evals),max(evals)
        ranked=[]
        for c in candidates:
            cid=c.experiment_id
            b=bayes_scores.get(cid,0.0); e=eig_scores.get(cid,0.0); a=affinities[cid]
            bn=(b-bmin)/(bmax-bmin+1e-12); en=(e-emin)/(emax-emin+1e-12); an=(a+1.0)/2.0
            combined=(1-ggt_weight)*(0.60*bn+0.40*en)+ggt_weight*an
            ranked.append({'candidate':c,'bayesian_score':b,'eig_per_cost':e,'ggt_affinity':a,'combined_score':float(combined)})
        return sorted(ranked,key=lambda x:x['combined_score'],reverse=True)


class FiveCheckpointResearchBrain:
    """Frozen ensemble facade compatible with the existing ResearchAgent/selector."""

    def __init__(self, loaded_checkpoints, tokenizer_path=None):
        self.loaded_checkpoints = loaded_checkpoints
        self.seeds = sorted(loaded_checkpoints)
        self.brains = {
            seed: GGTResearchBrain(
                checkpoint_path=loaded_checkpoints[seed]["path"],
                tokenizer_path=tokenizer_path,
                device=str(next(loaded_checkpoints[seed]["model"].parameters()).device),
            )
            for seed in self.seeds
        }
        self.device = self.brains[self.seeds[0]].device
        self.model = self.brains[self.seeds[0]].model
        self.checkpoint_path = ";".join(
            loaded_checkpoints[seed]["path"] for seed in self.seeds
        )
        self.checkpoint_paths = {
            seed: loaded_checkpoints[seed]["path"]
            for seed in self.seeds
        }

    def build_state_text(self, hypotheses, selector_history):
        return self.brains[self.seeds[0]].build_state_text(
            hypotheses,
            selector_history,
        )

    def candidate_affinity(self, state_text, candidate_text):
        values = [
            self.brains[seed].candidate_affinity(
                state_text,
                candidate_text,
            )
            for seed in self.seeds
        ]
        return float(sum(values) / len(values))

    def rank(self, state_text, candidates, bayes_scores, eig_scores, ggt_weight=0.35):
        affinities = {}
        for candidate in candidates:
            text = (
                f"Experiment {candidate.experiment_id}. "
                f"Configuration {candidate.config_name}. "
                f"Hypothesis {candidate.hypothesis_id}. "
                f"Reason: {candidate.reason}."
            )
            affinities[candidate.experiment_id] = self.candidate_affinity(
                state_text,
                text,
            )

        bvals = list(bayes_scores.values()) or [0.0]
        evals = list(eig_scores.values()) or [0.0]
        bmin, bmax = min(bvals), max(bvals)
        emin, emax = min(evals), max(evals)

        ranked = []
        for candidate in candidates:
            cid = candidate.experiment_id
            bayes = bayes_scores.get(cid, 0.0)
            eig = eig_scores.get(cid, 0.0)
            affinity = affinities[cid]

            bayes_norm = (bayes - bmin) / (bmax - bmin + 1e-12)
            eig_norm = (eig - emin) / (emax - emin + 1e-12)
            affinity_norm = (affinity + 1.0) / 2.0

            combined = (
                (1.0 - ggt_weight)
                * (0.60 * bayes_norm + 0.40 * eig_norm)
                + ggt_weight * affinity_norm
            )

            ranked.append({
                "candidate": candidate,
                "bayesian_score": bayes,
                "eig_per_cost": eig,
                "ggt_affinity": affinity,
                "combined_score": float(combined),
            })

        return sorted(
            ranked,
            key=lambda item: item["combined_score"],
            reverse=True,
        )
