from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class JobRequest(BaseModel):
    source: str = Field("demo", pattern="^(demo|upload)$", description="'demo' = bundled sklearn dataset, 'upload' = a CSV sent via /api/uploads")
    upload_id: Optional[str] = None
    target_column: Optional[str] = None
    task_type: str = Field("auto", pattern="^(auto|classification|regression)$")
    n_repeats: int = Field(3, ge=1, le=10)
    max_experiments: int = Field(5, ge=1, le=6)
    max_rows: int = Field(5000, ge=20, le=200000)
    seed: int = Field(42, ge=0, le=2**31 - 1)
    use_ggt_ranking: bool = True
    label: Optional[str] = Field(None, max_length=80)


class AskRequest(BaseModel):
    question: str = Field("", max_length=300)
