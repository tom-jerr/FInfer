"""FInfer KDA flow control on Humanize: @local/kda:chase and @local/kda:review."""

from __future__ import annotations

import datetime
import json
from collections.abc import Callable
from typing import Any, Literal

import pydantic

from hmz.flows import (
    Agent,
    AgentCollection,
    Budget,
    BudgetExceeded,
    EnvCollection,
    EnvFileNotFound,
    FilesEnvMixin,
    FlowContext,
    FlowParams,
    LocalEnv,
    ShellEnvMixin,
    StopHookParams,
    StopHookResult,
    flow,
)


class Workspace(LocalEnv, ShellEnvMixin, FilesEnvMixin):
    """Local repo workspace with shell execution and file I/O."""


class Envs(EnvCollection):
    workspace: Workspace


class ChaseAgents(AgentCollection):
    first_chaser: Agent
    second_chaser: Agent


class ReviewAgents(AgentCollection):
    builder: Agent
    reviewer: Agent


class ChaseParams(FlowParams):
    task_dir: str
    target: float | None = None
    first_chaser_duration: float | None = pydantic.Field(default=None, ge=0)
    first_chaser_cost: float | None = pydantic.Field(default=None, ge=0)
    first_chaser_output_tokens: int | None = pydantic.Field(default=None, ge=0)
    second_chaser_duration: float | None = pydantic.Field(default=None, ge=0)
    second_chaser_cost: float | None = pydantic.Field(default=None, ge=0)
    second_chaser_output_tokens: int | None = pydantic.Field(default=None, ge=0)
    ledger_window: int = pydantic.Field(default=6, ge=1)
    notes_max_lines: int = pydantic.Field(default=60, ge=10)


class ReviewParams(FlowParams):
    task_dir: str
    kind: Literal["kernel", "engine"]
    max_rounds: int = pydantic.Field(default=6, ge=1)
    notes_max_lines: int = pydantic.Field(default=60, ge=10)


class Review(pydantic.BaseModel):
    """Structured RLCR review verdict; nits never block approval."""

    model_config = {"extra": "forbid"}

    blockers: list[str] = pydantic.Field(
        description="Blocking correctness, contract, reward-hacking, or build/test failures (file:line)."
    )
    majors: list[str] = pydantic.Field(
        description="Major precision, generalization, invariance, or evidence gaps that must be fixed."
    )
    nits: list[str] = pydantic.Field(
        description="Optional style or minor cleanup suggestions; never block PASS."
    )
    summary: str = pydantic.Field(
        description="Concise summary of verification checks, metrics, and remaining risk."
    )


def _quota(params: ChaseParams, role: str) -> Budget | None:
    duration = getattr(params, f"{role}_duration")
    cost = getattr(params, f"{role}_cost")
    tokens = getattr(params, f"{role}_output_tokens")
    if duration is None and cost is None and tokens is None:
        return None
    return Budget(
        duration=None if duration is None else datetime.timedelta(seconds=duration),
        cost=cost,
        output_tokens=tokens,
        graceful=False,
    )


async def _git(ws: Workspace, *args: str) -> tuple[int, str, str]:
    return await ws.exec(["git", *args])


async def _read_text(ws: Workspace, path: str, default: str = "") -> str:
    try:
        return (await ws.read(path)).decode("utf-8", errors="replace")
    except EnvFileNotFound:
        return default


async def _gate(ws: Workspace, task_dir: str, base_ref: str) -> dict[str, Any]:
    _, out, err = await ws.exec(["python3", "kda/judge/gate.py", task_dir, "--base-ref", base_ref])
    try:
        return json.loads(out.strip().splitlines()[-1])
    except Exception:
        tail = "\n".join((out + "\n" + err).strip().splitlines()[-40:])
        return {"pass": False, "stage": "gate_json", "metric": None, "tail": tail}


def _make_stop_hook(
    ws: Workspace, task_dir: str, base_ref_fn: Callable[[], str], notes_max: int
):
    async def _on_stop(params: StopHookParams) -> StopHookResult:
        if params.again >= 2:
            return StopHookResult()
        notes = await _read_text(ws, f"{task_dir}/docs/notes.md")
        if notes and len(notes.splitlines()) > notes_max:
            return StopHookResult(block=True, reason="prune docs/notes.md to distilled lessons")
        g = await _gate(ws, task_dir, base_ref_fn())
        if not g.get("pass"):
            return StopHookResult(
                block=True,
                reason=f"Gate failed at {g.get('stage')}:\n{g.get('tail', '')}\nFix it before ending your turn.",
            )
        return StopHookResult()

    return _on_stop


def _chase_prompt(
    task_prompt: str,
    task: str,
    task_dir: str,
    incumbent: dict[str, Any],
    ledger_lines: list[str],
    code_paths: list[str],
    notes_max: int,
) -> str:
    recent = "\n".join(ledger_lines) if ledger_lines else "(none yet)"
    return (
        f"{task_prompt.strip()}\n\n"
        f"## Task\n{task}\n\n"
        "## Harness facts\n"
        f"- Incumbent: {json.dumps(incumbent)}\n"
        f"- Recent ledger ({len(ledger_lines)} turns):\n{recent}\n"
        "- Rules:\n"
        f"  - Edit only {code_paths} plus `{task_dir}/docs/`.\n"
        f"  - Never touch `{task_dir}/state/`, `{task_dir}/bench/`, or `{task_dir}/baseline/`.\n"
        f"  - Run `python3 kda/judge/gate.py {task_dir}` before ending the turn.\n"
        f"  - Keep `{task_dir}/docs/notes.md` to at most {notes_max} lines of distilled lessons, deleting stale ones.\n"
    )


async def _revert_except_docs(ws: Workspace, task_dir: str, base: str) -> None:
    _, out, _ = await _git(ws, "status", "--porcelain")
    docs_prefix = f"{task_dir}/docs/"
    for line in out.splitlines():
        if len(line) < 4:
            continue
        p = line[3:].split(" -> ")[-1].strip('"')
        if p.startswith(docs_prefix):
            continue
        if line[:2] == "??":
            await _git(ws, "clean", "-fd", "--", p)
        else:
            await _git(ws, "checkout", base, "--", p)


@flow(agents=ChaseAgents, envs=Envs, params=ChaseParams, resumable=True)
async def chase(
    task: str, *, agents: ChaseAgents, envs: Envs, params: ChaseParams, ctx: FlowContext
) -> str:
    """Two model families take fresh turns optimizing a KDA task under deterministic gates."""
    ws = envs["workspace"]
    task_dir = params.task_dir.rstrip("/")
    _, dirty, _ = await _git(ws, "status", "--porcelain")
    if dirty.strip():
        raise RuntimeError("start from a clean tree on a dedicated branch")

    contract = json.loads(await _read_text(ws, f"{task_dir}/contract.json"))
    code_paths: list[str] = list(contract["code_paths"])
    task_prompt = await _read_text(ws, f"{task_dir}/prompt.md")
    inc_path, ledger_path = f"{task_dir}/state/incumbent.json", f"{task_dir}/state/ledger.jsonl"

    inc_raw = await _read_text(ws, inc_path)
    if not inc_raw:
        g0 = await _gate(ws, task_dir, "HEAD")
        if not g0.get("pass") or g0.get("metric") is None:
            raise RuntimeError(f"Baseline gate failed: {g0}")
        _, sha, _ = await _git(ws, "rev-parse", "--short", "HEAD")
        incumbent = {"turn": 0, "agent": "baseline", "metric": g0["metric"], "commit": sha.strip()}
        await ws.write(inc_path, (json.dumps(incumbent, indent=2) + "\n").encode("utf-8"))
        await _git(ws, "add", inc_path)
        await _git(ws, "commit", "-m", f"kda({contract['task_id']}): seed baseline metric={incumbent['metric']}")
    else:
        incumbent = json.loads(inc_raw)

    if params.target is not None and incumbent["metric"] >= params.target:
        return f"Target already reached: {incumbent}"

    roles = ("first_chaser", "second_chaser")
    quotas = {r: _quota(params, r) for r in roles}
    anchor = {"ref": "HEAD"}
    for r in roles:
        agents[r].on_stop(_make_stop_hook(ws, task_dir, lambda: anchor["ref"], params.notes_max_lines))

    state = ctx.state
    assert state is not None
    turn = int(state["turn"]) if "turn" in state else 1
    while True:
        role = roles[(turn - 1) % 2]
        chaser = agents[role]
        agent_label = f"{chaser.harness.value}/{chaser.model}"
        ledger_raw = await _read_text(ws, ledger_path)
        window = [l for l in ledger_raw.splitlines() if l.strip()][-params.ledger_window :]
        prompt = _chase_prompt(
            task_prompt, task, task_dir, incumbent, window, code_paths, params.notes_max_lines
        )

        turn_start = (await _git(ws, "rev-parse", "HEAD"))[1].strip()
        anchor["ref"] = turn_start

        hit_quota = False
        session = await chaser.spawn()
        try:
            await chaser.run(prompt, session=session, env=ws, budget=quotas[role])
        except BudgetExceeded as err:
            if not err.own:
                raise
            hit_quota = True

        await _git(ws, "reset", "--soft", turn_start)
        await _git(ws, "reset", turn_start)
        g = await _gate(ws, task_dir, turn_start)
        metric = g.get("metric")
        stage = str(g.get("stage", "unknown"))
        kept = bool(g.get("pass")) and metric is not None and float(metric) > float(incumbent["metric"])

        if kept:
            status = "kept"
            incumbent = {"turn": turn, "agent": agent_label, "metric": metric, "commit": turn_start[:7]}
            await ws.write(inc_path, (json.dumps(incumbent, indent=2) + "\n").encode("utf-8"))
            commit_msg = f"kda({contract['task_id']}): turn {turn} {agent_label} metric={metric} (kept)"
        else:
            status = "quota" if hit_quota else ("gate_fail" if not g.get("pass") else "reverted")
            await _revert_except_docs(ws, task_dir, turn_start)
            commit_msg = f"kda({contract['task_id']}): turn {turn} {agent_label} {status}"

        entry = {
            "turn": turn,
            "agent": agent_label,
            "status": status,
            "metric": metric,
            "incumbent_metric": incumbent["metric"],
            "commit": turn_start[:7],
            "stage": stage,
        }
        await ws.write(ledger_path, (ledger_raw + json.dumps(entry) + "\n").encode("utf-8"))
        await _git(ws, "add", "-A")
        await _git(ws, "commit", "-m", commit_msg)
        if kept:
            _, new_sha, _ = await _git(ws, "rev-parse", "--short", "HEAD")
            incumbent["commit"] = new_sha.strip()
            await ws.write(inc_path, (json.dumps(incumbent, indent=2) + "\n").encode("utf-8"))
            await _git(ws, "add", inc_path)
            await _git(ws, "commit", "--amend", "--no-edit")

        state["turn"] = turn = turn + 1
        if params.target is not None and float(incumbent["metric"]) >= params.target:
            return f"Target {params.target} reached at turn {turn - 1}: {json.dumps(incumbent)}"


def _render_judge_report(v: Review, gate_res: dict[str, Any]) -> str:
    findings = (
        [f"- [BLOCKER] {x}" for x in v.blockers]
        + [f"- [MAJOR] {x}" for x in v.majors]
        + [f"- [MINOR] {x}" for x in v.nits]
    )
    findings_block = "\n".join(findings) if findings else "None."
    passed = bool(gate_res.get("pass")) and not v.blockers and not v.majors
    return (
        f"## Findings\n\n{findings_block}\n\n"
        f"## Evidence Check\n\n- Gate: pass={gate_res.get('pass')} stage={gate_res.get('stage')} metric={gate_res.get('metric')}\n"
        f"- Summary: {v.summary}\n\n"
        f"## Final Verdict\n\nVERDICT: {'PASS' if passed else 'REJECT'}\n"
    )


@flow(agents=ReviewAgents, envs=Envs, params=ReviewParams, resumable=True)
async def review(
    task: str, *, agents: ReviewAgents, envs: Envs, params: ReviewParams, ctx: FlowContext
) -> str:
    """RLCR review loop: builder with stop-hook gate + fresh cross-family reviewer."""
    ws = envs["workspace"]
    task_dir = params.task_dir.rstrip("/")
    state = ctx.state
    assert state is not None
    if "start_commit" not in state:
        _, sha, _ = await _git(ws, "rev-parse", "HEAD")
        state["start_commit"] = sha.strip()
    start_commit = str(state["start_commit"])

    builder, reviewer = agents["builder"], agents["reviewer"]
    builder.on_stop(_make_stop_hook(ws, task_dir, lambda: start_commit, params.notes_max_lines))
    rubric = await _read_text(ws, f"kda/judge/judge_prompt_{params.kind}.md")
    working = await builder.spawn()
    prompt = str(state["notes"]) if "notes" in state else task
    start_round = int(state["round"]) if "round" in state else 1
    last_issues = "max_rounds reached"

    for r in range(start_round, params.max_rounds + 1):
        said = await builder.run(prompt, session=working, env=ws)
        g = await _gate(ws, task_dir, start_commit)
        _, diff_stat, _ = await _git(ws, "diff", "--stat", start_commit)
        rev_prompt = (
            f"{rubric}\n\n## Task Directory\n`{task_dir}`\n\n"
            f"## Deterministic Gate JSON\n```json\n{json.dumps(g, indent=2)}\n```\n\n"
            f"## Diff Scope vs `{start_commit[:8]}`\n```\n{diff_stat.strip()}\n```\n\n"
            "What the builder said as it ended its last turn is below. It is its own account of its work, "
            "not evidence of it: hold every claim in it to what the repository shows.\n\n"
            f"<agent_said>\n{said}\n</agent_said>\n\n"
            "Inspect the repository files and diff directly, then return the structured Review."
        )
        verdict = await reviewer.run(rev_prompt, session=await reviewer.spawn(), env=ws, output_schema=Review)
        report_md = _render_judge_report(verdict, g)
        await ws.write(f"{task_dir}/docs/judge_report.md", report_md.encode("utf-8"))

        if g.get("pass") and not verdict.blockers and not verdict.majors:
            _, dirty, _ = await _git(ws, "status", "--porcelain")
            if dirty.strip():
                await _git(ws, "add", "-A")
                await _git(ws, "commit", "-m", f"kda({task_dir}): RLCR review PASS (round {r})")
            for k in ("notes", "round", "start_commit"):
                if k in state:
                    del state[k]
            return verdict.summary

        issues = []
        if not g.get("pass"):
            issues.append(f"Gate failed at {g.get('stage')}:\n{g.get('tail', '')}")
        if verdict.blockers:
            issues.append("Blockers:\n" + "\n".join(f"- {b}" for b in verdict.blockers))
        if verdict.majors:
            issues.append("Majors:\n" + "\n".join(f"- {m}" for m in verdict.majors))
        last_issues = "\n".join(issues)
        nits_txt = ("\nOptional nits (do not block):\n" + "\n".join(f"- {n}" for n in verdict.nits)) if verdict.nits else ""
        prompt = f"Fix the blocking/major findings below and re-run the gate:\n\n{last_issues}{nits_txt}"
        state["notes"] = prompt
        state["round"] = r + 1

    return f"Review stopped after max_rounds={params.max_rounds} with open issues:\n{last_issues}"
