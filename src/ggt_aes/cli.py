"""Command line interface:  python -m ggt_aes {serve|run|status}"""
from __future__ import annotations

import argparse
import json
import sys

from .settings import get_settings


def _cmd_serve(args) -> int:
    import uvicorn

    s = get_settings()
    s.ensure_dirs()
    host, port = args.host or s.host, args.port or s.port
    print(f"\n  GGT-AES dashboard  ->  http://{host}:{port}   (API docs: /api/docs)\n")
    uvicorn.run("ggt_aes.dashboard.app:create_app", factory=True, host=host, port=port, reload=args.reload,
                log_level="info")
    return 0


def _cmd_run(args) -> int:
    from .discovery import DiscoveryConfig, run_discovery

    cfg = DiscoveryConfig.from_defaults(
        data_path=args.csv or "", target_column=args.target or "", task_type=args.task,
        seed=args.seed, n_repeats=args.repeats, max_rows=args.max_rows, max_experiments=args.max_experiments,
        use_ggt_ranking=not args.no_ggt, label=args.label or "",
    )
    out = run_discovery(cfg, progress=lambda e: print(f"  [{e.get('stage')}] {e.get('experiment_id') or e.get('next') or ''}".rstrip()))
    print(json.dumps(out, indent=2))
    print("\nOpen the dashboard to inspect it:  python run_dashboard.py")
    return 0 if out["workflow_audit_status"] == "PASS" else 2


def _cmd_status(_args) -> int:
    from .ggt.checkpoints import checkpoint_status

    s = get_settings()
    print(json.dumps({"project_root": str(s.project_root), "runs_dir": str(s.runs_dir),
                      "checkpoints": checkpoint_status(s)}, indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ggt_aes", description="LLM-free AI Discovery Scientist Agent (GGT-guided)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sv = sub.add_parser("serve", help="start the FastAPI dashboard")
    sv.add_argument("--host"); sv.add_argument("--port", type=int); sv.add_argument("--reload", action="store_true")
    sv.set_defaults(fn=_cmd_serve)

    rn = sub.add_parser("run", help="execute one discovery run from the terminal")
    rn.add_argument("--csv", help="path to your CSV (omit for the bundled demo)")
    rn.add_argument("--target", help="target column (required with --csv)")
    rn.add_argument("--task", default="auto", choices=["auto", "classification", "regression"])
    rn.add_argument("--repeats", type=int, default=3); rn.add_argument("--max-experiments", type=int, default=5)
    rn.add_argument("--max-rows", type=int, default=5000); rn.add_argument("--seed", type=int, default=42)
    rn.add_argument("--no-ggt", action="store_true", help="disable the frozen-GGT ranking prior")
    rn.add_argument("--label")
    rn.set_defaults(fn=_cmd_run)

    st = sub.add_parser("status", help="show checkpoint folder status")
    st.set_defaults(fn=_cmd_status)

    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
