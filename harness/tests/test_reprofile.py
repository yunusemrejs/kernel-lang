"""Unit tests for STEP A lower-swap re-profile helpers (flagging, parser, decision rule, report)."""

from __future__ import annotations

from model.profile_ops_matched import _parse_test_backend_ops_stdout
from model.reprofile_report import _apply_decision_rule, build_reprofile_summary_and_md
from model.telemetry import SWAP_FLAG_THRESHOLD_MB, evaluate_run_flags


def test_evaluate_run_flags_thresholds() -> None:
    clean = evaluate_run_flags(
        {"swap_delta_mb": SWAP_FLAG_THRESHOLD_MB, "thermal_before": "nominal", "thermal_after": "nominal"}
    )
    assert not clean["flagged"]
    assert clean["reasons"] == []

    swap_over = evaluate_run_flags(
        {"swap_delta_mb": SWAP_FLAG_THRESHOLD_MB + 0.01, "thermal_before": "nominal", "thermal_after": "nominal"}
    )
    assert swap_over["flagged"]
    assert swap_over["swap_flag"]
    assert not swap_over["thermal_flag"]

    therm_after = evaluate_run_flags(
        {"swap_delta_mb": -16.0, "thermal_before": "nominal", "thermal_after": "fair"}
    )
    assert therm_after["flagged"]
    assert not therm_after["swap_flag"]
    assert therm_after["thermal_flag"]


def test_parse_test_backend_ops_stdout() -> None:
    sample = (
        "  MUL_MAT(name=q4_0_ffn_gate_up_m1024,type=f32,ne=[12288,1024,1,1],op_params=[],"
        "sources=q4_0[4096,12288,1,1],f32[4096,1024,1,1]):  348 runs - 24102.35 us/run - 96512 kB/run - 3.82 GB/s\n"
    )
    parsed = _parse_test_backend_ops_stdout(sample)
    assert "q4_0_ffn_gate_up_m1024" in parsed
    row = parsed["q4_0_ffn_gate_up_m1024"]
    assert row["runs"] == 348
    assert abs(row["us_per_run"] - 24102.35) < 1e-6
    assert row["kb_per_run"] == 96512
    assert abs(row["reported_gib_s"] - 3.82) < 1e-6


def test_decision_rule_verdicts() -> None:
    def _mk(r1k: float, r8k: float) -> dict:
        return {
            "q4_0_vs_mlx": {
                "prefill_1k": {"ratio_median": r1k},
                "prefill_8k": {"ratio_median": r8k},
            },
            "q4_k_m_vs_mlx": {
                "prefill_1k": {"ratio_median": r1k},
                "prefill_8k": {"ratio_median": r8k},
            },
        }

    assert _apply_decision_rule(_mk(1.52, 1.44))["verdict"] == "CONTINUE_M1"
    assert _apply_decision_rule(_mk(1.37, 1.33))["verdict"] == "CONTINUE_M1"
    assert _apply_decision_rule(_mk(1.12, 1.10))["verdict"] == "STOP"
    assert _apply_decision_rule(_mk(1.22, 1.12))["verdict"] == "BORDERLINE"


def test_reprofile_report_separates_flagged_runs() -> None:
    def _rec(rt: str, rnd: int, rg: str, val: float, flagged: bool) -> dict:
        return {
            "runtime": rt,
            "regime_cmd": rg,
            "round": rnd,
            "attempt": 0,
            "extracted_samples_ts": {rg: [val]},
            "telemetry_summary": {
                "thermal_before": "nominal",
                "thermal_after": "fair" if flagged else "nominal",
                "memory_pressure_free_pct_before": 70,
                "memory_pressure_free_pct_after": 68,
                "swap_used_mb_before": 5000.0,
                "swap_used_mb_after": 5000.0,
                "swap_delta_mb": 0.0,
            },
            "flags": {"flagged": flagged, "reasons": ["thermal=nominal->fair"] if flagged else []},
        }

    state = {
        "formats": {
            "llama_q4_0": {"file_size_gb": 5.38, "tensor_data_gb": 5.36, "n_params": 9_000_000_000, "bpw_tensor": 4.76, "bpw_file": 4.78, "n_layers": 32},
            "llama_q4_k_m": {"file_size_gb": 5.68, "tensor_data_gb": 5.66, "n_params": 9_000_000_000, "bpw_tensor": 5.06, "bpw_file": 5.07, "n_layers": 32},
            "mlx_4bit_g64": {"safetensors_total_gb": 5.95, "text_tensor_gb": 5.04, "text_logical_params": 8_950_000_000, "effective_bpw_text": 4.50, "effective_bpw_all": 4.90, "n_layers": 32},
            "comparison": {"q4_0_minus_mlx_bpw": 0.26, "q4_0_within_0_3_bpw_of_mlx": True, "q4_k_m_minus_mlx_bpw": 0.56, "q4_k_m_within_0_3_bpw_of_mlx": False},
        },
        "pre_measurement_telemetry": {
            "thermal": {"thermal_state": "nominal"},
            "memory_pressure": {"free_pct": 70},
            "swapusage": {"used_mb": 5000.0, "total_mb": 6144.0},
            "disk_home": {"avail_gib": 60.0},
            "top_processes_rss": [{"pid": 1, "rss_mb": 100.0, "comm": "test"}],
        },
        "run_log_1k": [
            _rec("llama_q4_0", 1, "prefill_1k", 240.0, False),
            _rec("llama_q4_0", 2, "prefill_1k", 242.0, False),
            _rec("llama_q4_0", 2, "prefill_1k", 120.0, True),  # flagged outlier must NOT pollute clean median!
            _rec("llama_q4_k_m", 1, "prefill_1k", 236.0, False),
            _rec("llama_q4_k_m", 2, "prefill_1k", 238.0, False),
            _rec("mlx_lm_4bit", 1, "prefill_1k", 160.0, False),
            _rec("mlx_lm_4bit", 2, "prefill_1k", 162.0, False),
        ],
        "run_log_8k": [
            _rec("llama_q4_0", 1, "prefill_8k", 210.0, False),
            _rec("llama_q4_0", 2, "prefill_8k", 212.0, False),
            _rec("llama_q4_k_m", 1, "prefill_8k", 205.0, False),
            _rec("llama_q4_k_m", 2, "prefill_8k", 207.0, False),
            _rec("mlx_lm_4bit", 1, "prefill_8k", 145.0, False),
            _rec("mlx_lm_4bit", 2, "prefill_8k", 147.0, False),
        ],
    }
    summary, md = build_reprofile_summary_and_md(state)
    q40_1k = summary["runtimes"]["llama_q4_0"]["regimes"]["prefill_1k"]
    assert q40_1k["n_clean"] == 2
    assert q40_1k["n_flagged"] == 1
    assert abs(q40_1k["primary"]["median"] - 241.0) < 1e-6
    assert summary["decision"]["verdict"] == "CONTINUE_M1"
    assert "powermetrics is unavailable (no sudo)" in md
    assert "Flagged Runs Summary" in md
