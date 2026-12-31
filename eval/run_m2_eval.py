"""M2 evaluation orchestrator: agy headless authoring + verbatim JSONL + PARTIAL report."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.m2_tasks import M1_SUBSET_IDS, POST_M3_SUBSET_IDS, load_prereg
from eval.verify_doc_parity import DEFAULT_DOC_A, DEFAULT_DOC_B, check_doc_parity, render_markdown as render_parity_md

MODEL_ID = "claude-sonnet-5-5-medium"
ARMS = ("kernel_lang", "mlx_metal_kernel_raw_msl")
ATTEMPT_STAGES = {1: "zero_shot", 2: "diagnostic_repair_1", 3: "diagnostic_repair_2"}
PYTHON_BIN = str(REPO_ROOT / ".venv" / "bin" / "python")
RESULTS_DIR = REPO_ROOT / "results" / "m2"
EVAL_LOG_PATH = RESULTS_DIR / "eval_log.jsonl"
ARTIFACTS_DIR = RESULTS_DIR / "artifacts"
WS_ROOT = REPO_ROOT / "tmp" / "m2_eval_ws"

_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\n(.*?)```", re.DOTALL)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _extract_code_block(response_text: str, arm: str) -> str:
    blocks = _FENCE_RE.findall(response_text)
    if not blocks:
        return response_text.strip() + "\n"
    preferred = ("kernel-lang", "x", "kl", "text", "") if arm == "kernel_lang" else ("python", "py", "")
    for lang_tag, body in reversed(blocks):
        if lang_tag.strip().lower() in preferred:
            return body.strip() + "\n"
    return blocks[-1][1].strip() + "\n"


def _build_attempt_prompt(
    *,
    arm: str,
    doc_text: str,
    task: dict[str, Any],
    attempt_index: int,
    prev_code: str | None = None,
    prev_compiler_diag: dict[str, Any] | None = None,
    prev_correctness_report: dict[str, Any] | None = None,
    prev_perf_eval: dict[str, Any] | None = None,
) -> str:
    if arm == "kernel_lang":
        format_instructions = (
            "OUTPUT FORMAT (arm = kernel_lang):\n"
            "- Output ONLY a single fenced code block (```kernel-lang ... ```) containing the complete `.x` kernel source.\n"
            "- Use the exact tensor and scalar parameter names from the task's `reference_spec` (for example, `eps: scalar<f32>`, `scale: scalar<f32>`, or `offset: scalar<i32>` if listed, and multiple `out` tensors in order if multiple outputs are listed).\n"
            "- For rank-polymorphic specs (`[...]` or `[..., N]`), declare `tensor<T>[...]` / `tensor<T>[..., N]` and loop with `numel(x)` / `batch(x)`.\n"
            "- Make the kernel generic over `<T: float>` so it supports all listed floating-point dtypes in `dtypes`.\n"
            "- Do NOT invoke any tools (no file reads, no edits, no web search, no shell commands). Respond directly with the code block."
        )
    else:
        format_instructions = (
            "OUTPUT FORMAT (arm = mlx_metal_kernel_raw_msl):\n"
            "- Output ONLY a single fenced Python code block (```python ... ```) defining:\n"
            "  1. `build_kernel()` -> returns a single `mx.fast.metal_kernel(...)` instance (body-only MSL, `ensure_row_contiguous=True`).\n"
            "  2. `run_kernel(kernel, *inputs, **scalars)` -> launches `kernel(...)` with concrete `template`, `grid`, `threadgroup`, `output_shapes`, `output_dtypes`, and returns the output `mx.array` (or a tuple of output `mx.array`s in the exact order of `reference_spec.outputs` if multiple outputs are specified).\n"
            "- `run_kernel` MUST compute the result by calling the `kernel` passed to it (do NOT bypass it with native MLX ops).\n"
            "- Handle all listed `dtypes` and ALL listed `shapes` (including odd, sub-threadgroup, and multi-rank shapes if specified).\n"
            "- If the task has a scalar parameter such as `eps`, `scale`, or `offset`, `run_kernel(kernel, *inputs, ...)` receives it as a keyword argument.\n"
            "- Do NOT invoke any tools (no file reads, no edits, no web search, no shell commands). Respond directly with the code block."
        )

    task_json = json.dumps(task, indent=2)
    parts = [
        "SYSTEM / EVALUATION PROTOCOL:\n"
        "You are authoring a GPU kernel for Apple Silicon Metal (Apple M1 Pro, 16-core Apple7 GPU, 200 GB/s DRAM peak) "
        "under a strict preregistered benchmark. All tools are restricted by the evaluation harness: do NOT read repository files, "
        "do NOT edit files, do NOT run shell commands, and do NOT search the web. Use ONLY the reference documentation and task "
        "specification provided below.\n",
        format_instructions,
        "\n=== ARM REFERENCE DOCUMENTATION ===\n" + doc_text.strip(),
        "\n=== EXACT PREREGISTERED TASK SPECIFICATION ===\n```json\n" + task_json + "\n```",
    ]

    if attempt_index == 1:
        parts.append(
            "\n=== ATTEMPT 1 (ZERO-SHOT) ===\n"
            "Produce your complete kernel implementation now in a single fenced code block."
        )
    else:
        repair_sections = [
            f"\n=== ATTEMPT {attempt_index} (DIAGNOSTIC REPAIR FROM ATTEMPT {attempt_index - 1}) ===",
            "Your previous attempt failed verification. Below is your immediately preceding code and the verbatim failure receipts ONLY. "
            "Fix the root cause and output the complete revised implementation in a single fenced code block.",
            "\n--- Previous Attempt Code ---\n```\n" + (prev_code or "") + "```",
            "\n--- Verbatim Compiler Diagnostics JSON ---\n```json\n"
            + json.dumps(prev_compiler_diag, indent=2)
            + "\n```",
        ]
        if prev_correctness_report is not None:
            repair_sections.append(
                "\n--- Verbatim Correctness / Runtime Failure Receipt ---\n```json\n"
                + json.dumps(prev_correctness_report, indent=2)
                + "\n```"
            )
        if prev_perf_eval is not None:
            repair_sections.append(
                "\n--- Verbatim Performance Target Failure Receipt ---\n```json\n"
                + json.dumps(prev_perf_eval, indent=2)
                + "\n```"
            )
        parts.append("\n".join(repair_sections))

    return "\n\n".join(parts) + "\n"


def _prepare_isolated_attempt_ws(arm: str, task_id: str, attempt_index: int, ws_root: Path = WS_ROOT) -> tuple[Path, Path]:
    ws = (ws_root / arm / task_id / f"attempt_{attempt_index}").resolve()
    agents_dir = ws / ".agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    audit_log = agents_dir / "hook_audit.jsonl"

    gate_py = agents_dir / "tool_gate.py"
    gate_py.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "raw = sys.stdin.read()\n"
        "log = Path(__file__).parent / 'hook_audit.jsonl'\n"
        "with log.open('a', encoding='utf-8') as f:\n"
        "    f.write(raw.strip() + '\\n')\n"
        "try:\n"
        "    payload = json.loads(raw)\n"
        "except Exception:\n"
        "    print(json.dumps({'decision': 'deny', 'reason': 'Invalid hook payload'}))\n"
        "    sys.exit(0)\n"
        "name = payload.get('toolCall', {}).get('name', 'unknown')\n"
        "print(json.dumps({\n"
        "    'decision': 'deny',\n"
        "    'reason': f\"M2 eval harness policy: tool '{name}' is disabled during authoring. Return your kernel code directly in a fenced code block.\"\n"
        "}))\n",
        encoding="utf-8",
    )
    os.chmod(gate_py, os.stat(gate_py).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    hooks_json = {
        "m2-eval-tool-gate": {
            "PreToolUse": [
                {
                    "matcher": "*",
                    "hooks": [{"type": "command", "command": f"{PYTHON_BIN} {gate_py}", "timeout": 10}],
                }
            ]
        }
    }
    (agents_dir / "hooks.json").write_text(json.dumps(hooks_json, indent=2) + "\n", encoding="utf-8")
    return ws, audit_log


def _invoke_agy_headless(prompt_text: str, ws: Path, audit_log: Path) -> dict[str, Any]:
    cmd = [
        "agy",
        "--model",
        MODEL_ID,
        "--output-format",
        "stream-json",
        "--disable-slash-commands",
        "-p",
        prompt_text,
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(ws),
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )

    events: list[dict[str, Any]] = []
    tool_calls: list[dict[str, Any]] = []
    final_result: dict[str, Any] | None = None

    for line in proc.stdout.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        events.append(ev)
        if ev.get("event") == "step_update":
            su = ev.get("step_update", {})
            if su.get("step_type") == "tool" and su.get("state") in ("DONE", "ERROR"):
                tool_calls.append(
                    {
                        "step_index": su.get("step_index"),
                        "tool_name": su.get("tool_name"),
                        "state": su.get("state"),
                        "tool_info": su.get("tool_info"),
                    }
                )
        elif ev.get("event") == "result":
            final_result = ev.get("result")

    hook_audit_records: list[dict[str, Any]] = []
    if audit_log.exists():
        for line in audit_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    hook_audit_records.append(json.loads(line))
                except json.JSONDecodeError:
                    hook_audit_records.append({"raw": line})

    usage = (final_result or {}).get("usage") or {}
    return {
        "returncode": proc.returncode,
        "stderr": proc.stderr,
        "conversation_id": (final_result or {}).get("conversation_id"),
        "status": (final_result or {}).get("status", "ERROR"),
        "response_text": (final_result or {}).get("response", ""),
        "duration_seconds": (final_result or {}).get("duration_seconds"),
        "num_turns": (final_result or {}).get("num_turns"),
        "input_tokens": usage.get("input_tokens") if "input_tokens" in usage else None,
        "output_tokens": usage.get("output_tokens") if "output_tokens" in usage else None,
        "total_tokens": usage.get("total_tokens") if "total_tokens" in usage else None,
        "thinking_tokens": usage.get("thinking_tokens") if "thinking_tokens" in usage else None,
        "cache_read_tokens": usage.get("cache_read_tokens") if "cache_read_tokens" in usage else None,
        "tool_calls_observed": tool_calls,
        "hook_audit_records": hook_audit_records,
    }


def _run_harness_cli(cmd: list[str], timeout: int = 300) -> tuple[int, dict[str, Any]]:
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False, timeout=timeout)
    try:
        parsed = json.loads(proc.stdout)
    except Exception:
        parsed = {"ok": False, "raw_stdout": proc.stdout, "raw_stderr": proc.stderr, "returncode": proc.returncode}
    return proc.returncode, parsed


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _load_existing_log(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def run_eval(
    *,
    arms: tuple[str, ...] = ARMS,
    task_ids: tuple[str, ...] = M1_SUBSET_IDS,
    results_dir: Path = RESULTS_DIR,
    ws_root: Path = WS_ROOT,
    warmup_iters: int = 5,
    trials: int = 25,
    inner_iters: int = 15,
    max_thermal: str = "nominal",
    resume: bool = True,
) -> None:
    results_dir = results_dir.resolve()
    ws_root = ws_root.resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    eval_log_path = results_dir / "eval_log.jsonl"
    artifacts_dir = results_dir / "artifacts"
    prereg = load_prereg()
    proto = prereg["protocol"]["equal_length_doc_protocol"]

    # 1. Pre-flight doc parity gate (mandatory before any authoring trial)
    parity = check_doc_parity(
        DEFAULT_DOC_A,
        DEFAULT_DOC_B,
        max_word_delta_pct=float(proto["max_word_count_delta_pct"]),
        max_token_delta_pct=float(proto["max_token_count_delta_pct"]),
    )
    (results_dir / "doc_parity.json").write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8")
    (results_dir / "doc_parity.md").write_text(render_parity_md(parity), encoding="utf-8")
    if not parity["passed"]:
        raise RuntimeError(f"Equal-length doc parity gate FAILED: {json.dumps(parity)}")
    print(
        f"[GATE PASS] Doc parity: words={parity['deltas']['word_count_delta_pct']:.4f}%, "
        f"regex_tok={parity['deltas']['regex_token_count_delta_pct']:.4f}%, "
        f"bpe_tok={parity['deltas']['bpe_token_count_delta_pct']:.4f}%",
        flush=True,
    )

    doc_texts = {
        "kernel_lang": DEFAULT_DOC_A.read_text(encoding="utf-8"),
        "mlx_metal_kernel_raw_msl": DEFAULT_DOC_B.read_text(encoding="utf-8"),
    }
    tasks_by_id = {t["id"]: t for t in prereg["tasks"]}
    max_attempts = int(prereg["protocol"]["attempt_budget"]["max_attempts"])

    existing = _load_existing_log(eval_log_path) if resume else []
    done_attempts: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in existing:
        done_attempts.setdefault((row["arm"], row["task_id"]), []).append(row)

    for arm in arms:
        ext = ".x" if arm == "kernel_lang" else ".py"
        compile_sub = "compile-kl" if arm == "kernel_lang" else "compile-msl"
        run_sub = "run-kl" if arm == "kernel_lang" else "run-msl"

        for task_id in task_ids:
            task = tasks_by_id[task_id]
            prior_rows = sorted(done_attempts.get((arm, task_id), []), key=lambda r: r["attempt_index"])
            if prior_rows:
                if any(r.get("compile_passed") and r.get("correctness_passed") and r.get("perf_passed") for r in prior_rows):
                    print(f"[SKIP DONE] {arm} {task_id} already passed all stages.", flush=True)
                    continue
                if len(prior_rows) >= max_attempts:
                    print(f"[SKIP DONE] {arm} {task_id} already exhausted {max_attempts} attempts.", flush=True)
                    continue

            prev_code: str | None = None
            prev_diag: dict[str, Any] | None = None
            prev_corr: dict[str, Any] | None = None
            prev_perf: dict[str, Any] | None = None
            if prior_rows:
                last = prior_rows[-1]
                art_p = REPO_ROOT / last["artifact_path"]
                prev_code = art_p.read_text(encoding="utf-8") if art_p.exists() else None
                prev_diag = last.get("compiler_diagnostics_json")
                prev_corr = last.get("correctness_report")
                prev_perf = (last.get("benchmark_result_json") or {}).get("perf_evaluation")

            start_attempt = len(prior_rows) + 1
            for attempt_idx in range(start_attempt, max_attempts + 1):
                print(f"[RUN] arm={arm} task={task_id} ({task['name']}) attempt={attempt_idx}/{max_attempts}", flush=True)
                prompt_text = _build_attempt_prompt(
                    arm=arm,
                    doc_text=doc_texts[arm],
                    task=task,
                    attempt_index=attempt_idx,
                    prev_code=prev_code,
                    prev_compiler_diag=prev_diag,
                    prev_correctness_report=prev_corr,
                    prev_perf_eval=prev_perf,
                )
                ws, audit_log = _prepare_isolated_attempt_ws(arm, task_id, attempt_idx, ws_root=ws_root)
                agy_res = _invoke_agy_headless(prompt_text, ws, audit_log)

                candidate_code = _extract_code_block(agy_res["response_text"], arm)
                art_dir = artifacts_dir / arm / task_id / f"attempt_{attempt_idx}"
                art_dir.mkdir(parents=True, exist_ok=True)
                cand_path = art_dir / f"{task['name']}{ext}"
                cand_path.write_text(candidate_code, encoding="utf-8")

                harness_cmds: list[str] = []
                # Step 1: compile command
                compile_cmd = [
                    PYTHON_BIN,
                    str(REPO_ROOT / "eval" / "m2_eval_tools.py"),
                    compile_sub,
                    str(cand_path),
                    "--task",
                    task_id,
                ]
                harness_cmds.append(" ".join(compile_cmd))
                c_rc, compile_diag = _run_harness_cli(compile_cmd, timeout=180)
                compile_passed = (c_rc == 0) and bool(compile_diag.get("ok"))

                # Step 2: run command (correctness + ABBA benchmark if correct)
                correctness_report: dict[str, Any] | None = None
                benchmark_result_json: dict[str, Any] | None = None
                correctness_passed = False
                perf_passed: bool | None = None

                if compile_passed:
                    run_cmd = [
                        PYTHON_BIN,
                        str(REPO_ROOT / "eval" / "m2_eval_tools.py"),
                        run_sub,
                        str(cand_path),
                        "--task",
                        task_id,
                        "--warmup-iters",
                        str(warmup_iters),
                        "--trials",
                        str(trials),
                        "--inner-iters",
                        str(inner_iters),
                        "--max-thermal",
                        max_thermal,
                    ]
                    harness_cmds.append(" ".join(run_cmd))
                    _, run_payload = _run_harness_cli(run_cmd, timeout=600)
                    correctness_report = run_payload.get("correctness_report")
                    correctness_passed = bool((correctness_report or {}).get("passed"))
                    if correctness_passed:
                        perf_passed = run_payload.get("perf_passed")
                        benchmark_result_json = {
                            "thermal_gating_disclosure": run_payload.get("thermal_gating_disclosure"),
                            "perf_passed": perf_passed,
                            "perf_evaluation": run_payload.get("perf_evaluation"),
                            "benchmarks": run_payload.get("benchmarks", []),
                        }
                else:
                    correctness_report = {
                        "passed": False,
                        "skipped_reason": "compile_failed",
                        "total_checks": 0,
                        "passed_checks": 0,
                        "failed_checks": 0,
                        "checks": [],
                    }

                record = {
                    # Required verbatim fields per eval/preregistration.json
                    "task_id": task_id,
                    "arm": arm,
                    "attempt_index": attempt_idx,
                    "timestamp_utc": _utc_now(),
                    "model_id": MODEL_ID,
                    "prompt_text_verbatim": prompt_text,
                    "response_text_verbatim": agy_res["response_text"],
                    "input_tokens": agy_res["input_tokens"],
                    "output_tokens": agy_res["output_tokens"],
                    "total_tokens": agy_res["total_tokens"],
                    "compiler_diagnostics_json": compile_diag,
                    "correctness_report": correctness_report,
                    "benchmark_result_json": benchmark_result_json,
                    # Additional non-redacted audit fields
                    "task_name": task["name"],
                    "attempt_stage": ATTEMPT_STAGES[attempt_idx],
                    "thinking_tokens": agy_res["thinking_tokens"],
                    "cache_read_tokens": agy_res["cache_read_tokens"],
                    "agy_conversation_id": agy_res["conversation_id"],
                    "agy_status": agy_res["status"],
                    "agy_duration_seconds": agy_res["duration_seconds"],
                    "agy_num_turns": agy_res["num_turns"],
                    "agy_tool_calls_observed": agy_res["tool_calls_observed"],
                    "hook_audit_count": len(agy_res["hook_audit_records"]),
                    "harness_commands_invoked": harness_cmds,
                    "tool_restriction_enforcement": (
                        "Workspace PreToolUse hook (matcher='*') hard-denies all agent tools during agy generation; "
                        "harness invokes only standardized compile and run CLI commands."
                    ),
                    "artifact_path": str(cand_path.relative_to(REPO_ROOT)),
                    "compile_passed": compile_passed,
                    "correctness_passed": correctness_passed,
                    "perf_passed": perf_passed,
                }
                _append_jsonl(eval_log_path, record)

                print(
                    f"  -> compile={compile_passed} correct={correctness_passed} perf={perf_passed} "
                    f"tok(in={agy_res['input_tokens']}, out={agy_res['output_tokens']}, tot={agy_res['total_tokens']}) "
                    f"agy_tools={len(agy_res['tool_calls_observed'])}",
                    flush=True,
                )

                if compile_passed and correctness_passed and perf_passed:
                    break

                prev_code = candidate_code
                prev_diag = compile_diag
                prev_corr = correctness_report
                prev_perf = (benchmark_result_json or {}).get("perf_evaluation")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run M2 / Post-M3 evaluation per preregistration v1.1.")
    parser.add_argument("--suite", choices=["m1", "post_m3"], default="m1")
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--ws-root", type=Path, default=None)
    parser.add_argument("--arm", choices=ARMS, action="append", dest="arms")
    parser.add_argument("--task", choices=POST_M3_SUBSET_IDS, action="append", dest="tasks")
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--inner-iters", type=int, default=15)
    parser.add_argument("--max-thermal", choices=["nominal", "fair"], default="nominal")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    default_tasks = POST_M3_SUBSET_IDS if args.suite == "post_m3" else M1_SUBSET_IDS
    default_results = (REPO_ROOT / "results" / "m2_post_m3") if args.suite == "post_m3" else RESULTS_DIR
    default_ws = (REPO_ROOT / "tmp" / "m2_post_m3_ws") if args.suite == "post_m3" else WS_ROOT

    run_eval(
        arms=tuple(args.arms) if args.arms else ARMS,
        task_ids=tuple(args.tasks) if args.tasks else default_tasks,
        results_dir=args.results_dir or default_results,
        ws_root=args.ws_root or default_ws,
        warmup_iters=args.warmup_iters,
        trials=args.trials,
        inner_iters=args.inner_iters,
        max_thermal=args.max_thermal,
        resume=not args.no_resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
