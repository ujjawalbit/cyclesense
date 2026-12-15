"""End-to-end CLI entrypoint to execute CycleSense Phases 1-6 reproducibly."""

from __future__ import annotations

import json

from src.data_audit import load_datasets, run_data_audit
from src.eda import run_eda
from src.modeling import run_phases_4_to_6


def main() -> None:
    print("Phase 1: Running dataset audit...")
    audit = run_data_audit(save_report=True)
    print(f"  Train shape: {audit['shapes']['train']}, Test shape: {audit['shapes']['test']}")
    print(
        "  Internal split (days 1-14 vs 15-19): "
        f"{audit['competition_internal_split']['train_days_1_14_rows']} / "
        f"{audit['competition_internal_split']['val_days_15_19_rows']}"
    )

    print("Phase 2: Running EDA and generating charts...")
    train_df, _, _ = load_datasets()
    eda_summary = run_eda(train_df, save_outputs=True)
    print(f"  Generated {len(eda_summary.get('generated_charts', []))} EDA charts.")

    print("Phases 4-6: Running validation comparison, selection, and final model export...")
    metadata = run_phases_4_to_6()
    print("  Completed!")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
