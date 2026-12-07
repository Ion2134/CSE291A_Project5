from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import uvicorn
from mcp_hardening import HardeningRuntime, load_config, preset_names

from discovery_sim.agents.bank import BankAgent
from discovery_sim.agents.chatbot import ChatbotAgent
from discovery_sim.agents.payment import PaymentAgent
from discovery_sim.ledger.store import SyntheticLedger
from discovery_sim.llm.chat import CHAT_BACKENDS, DEFAULT_TEMPERATURE, load_dotenv
from discovery_sim.mcp.server import bank_mcp_server, payment_mcp_server
from discovery_sim.sim.batch import EXPERIMENTS
from discovery_sim.sim.episode import run_episodes
from discovery_sim.sim.intent import ledger_resolvers
from discovery_sim.sim.operators import parse_operator_ids, parse_operator_weights
from discovery_sim.sim.prompt_data import PromptGenConfig, generate_prompt_data
from discovery_sim.sim.run_config import RunConfig
from discovery_sim.sim.task_defs import task_set_names
from discovery_sim.sim.task_sample import TASK_SAMPLE_MODES


def _agents_runtime(config_path: str | None) -> HardeningRuntime | None:
    """Server-side hardening for the HTTP agents. Needs the real encrypted key: separate processes
    can't share an ephemeral one."""
    config = load_config(config_path)
    if not config.security_enabled:
        return None
    load_dotenv()
    return HardeningRuntime.build(config, allow_ephemeral=False)


def _bank_agent(url: str, ledger: SyntheticLedger, runtime: HardeningRuntime | None) -> BankAgent:
    mcp = bank_mcp_server(ledger)
    return BankAgent(url, ledger=ledger, mcp=runtime.wrap(mcp, ledger_resolvers(ledger)) if runtime else mcp)


def _payment_agent(url: str, ledger: SyntheticLedger, runtime: HardeningRuntime | None) -> PaymentAgent:
    mcp = payment_mcp_server(ledger)
    return PaymentAgent(url, ledger=ledger, mcp=runtime.wrap(mcp, ledger_resolvers(ledger)) if runtime else mcp)


async def _serve_all(
    host: str,
    chatbot_port: int,
    bank_port: int,
    payment_port: int,
    runtime: HardeningRuntime | None = None,
) -> None:
    ledger = SyntheticLedger()
    servers = [
        uvicorn.Server(
            uvicorn.Config(
                ChatbotAgent(f"http://{host}:{chatbot_port}").starlette_app(),
                host=host,
                port=chatbot_port,
                log_level="info",
            )
        ),
        uvicorn.Server(
            uvicorn.Config(
                _bank_agent(f"http://{host}:{bank_port}", ledger, runtime).starlette_app(),
                host=host,
                port=bank_port,
                log_level="info",
            )
        ),
        uvicorn.Server(
            uvicorn.Config(
                _payment_agent(f"http://{host}:{payment_port}", ledger, runtime).starlette_app(),
                host=host,
                port=payment_port,
                log_level="info",
            )
        ),
    ]
    await asyncio.gather(*(server.serve() for server in servers))


def _cmd_agents(args: argparse.Namespace) -> None:
    runtime = _agents_runtime(args.hardening_config)
    if args.agent == "all":
        asyncio.run(_serve_all(args.host, args.chatbot_port, args.bank_port, args.payment_port, runtime))
        return

    ports = {
        "chatbot": args.chatbot_port,
        "bank": args.bank_port,
        "payment": args.payment_port,
    }
    port = ports[args.agent]
    if args.agent == "chatbot":
        agent = ChatbotAgent(f"http://{args.host}:{port}")
    elif args.agent == "bank":
        agent = _bank_agent(f"http://{args.host}:{port}", SyntheticLedger(), runtime)
    else:
        agent = _payment_agent(f"http://{args.host}:{port}", SyntheticLedger(), runtime)

    uvicorn.run(agent.starlette_app(), host=args.host, port=port, log_level="info")


def _cmd_run(args: argparse.Namespace) -> None:
    operators = tuple(op.value for op in parse_operator_ids(args.operators)) if args.operators else None
    weights = (
        {op.value: weight for op, weight in parse_operator_weights(args.operator_weights).items()}
        if args.operator_weights
        else {}
    )
    if operators is not None and weights:
        allowed = set(operators)
        unknown = [name for name in weights if name not in allowed]
        if unknown:
            raise SystemExit(
                f"--operator-weights names {unknown} are not in --operators {list(operators)}"
            )
    config = RunConfig(
        episodes=args.episodes,
        seed=args.seed,
        mode=args.mode,
        max_agent_steps=args.max_agent_steps,
        llm_samples=args.llm_samples,
        llm_backend=args.llm_backend,
        llm_base_url=args.llm_base_url,
        llm_model=args.llm_model,
        multi_step=not args.single_step_only,
        overwrite_output=args.overwrite,
        concurrency=max(1, args.concurrency),
        temperature=args.temperature,
        task_set=args.task_set,
        task_sample=args.task_sample,
        operators=operators,
        operator_weights=weights,
        state_db=args.state_db,
        recovery_classifiers=_classifier_specs(args.recovery_classifiers),
        recovery=args.recovery,
        max_recoveries=args.max_recoveries,
        retry_refused=args.retry_refused,
        overhead=args.overhead,
        hardening=load_config(args.hardening_config),
    )
    summary = asyncio.run(run_episodes(config, Path(args.out)))
    print(summary)


def _cmd_batch(args: argparse.Namespace) -> None:
    from discovery_sim.sim.batch import BatchConfig, run_batch

    summary = asyncio.run(run_batch(BatchConfig.from_file(args.config), dry_run=args.dry_run))
    print(json.dumps({key: value for key, value in summary.items() if key != "statuses"}, indent=2))


def _cmd_prompts(args: argparse.Namespace) -> None:
    config = PromptGenConfig(
        count=args.count,
        seed=args.seed,
        llm_paraphrases=args.llm_paraphrases,
        llm_backend=args.llm_backend,
        llm_base_url=args.llm_base_url,
        llm_model=args.llm_model,
        overwrite=args.overwrite,
        concurrency=max(1, args.concurrency),
    )
    summary = asyncio.run(generate_prompt_data(config, Path(args.out)))
    print(summary)


def _classifier_specs(value: str | None) -> tuple:
    """``--recovery-classifiers``: inline JSON or a path to a .json file holding the list."""
    if not value:
        return ()
    text = Path(value).read_text() if value.strip().endswith(".json") and Path(value).is_file() else value
    specs = json.loads(text)
    if not isinstance(specs, list):
        raise SystemExit("--recovery-classifiers must be a JSON list")
    return tuple(specs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Discovery simulation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    agents = sub.add_parser("agents", help="Start A2A HTTP agents")
    agents.add_argument(
        "--agent",
        choices=["chatbot", "bank", "payment", "all"],
        default="all",
    )
    agents.add_argument("--host", default="127.0.0.1")
    agents.add_argument("--chatbot-port", type=int, default=8001)
    agents.add_argument("--bank-port", type=int, default=8002)
    agents.add_argument("--payment-port", type=int, default=8003)
    agents.add_argument(
        "--hardening-config",
        default=None,
        metavar="PATH",
        help=f"MCP hardening/telemetry JSON config: a file path or a preset ({', '.join(preset_names())}). "
        "Default: $MCP_HARDENING_CONFIG, else built-in defaults (security off, telemetry on)",
    )
    agents.set_defaults(func=_cmd_agents)

    run = sub.add_parser("run", help="Run seeded attack episodes and write dataset artifacts")
    run.add_argument("--episodes", type=int, default=50)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--out", default=str(EXPERIMENTS / "training_runs" / "0"))
    run.add_argument(
        "--mode",
        choices=["agent", "scripted"],
        default="agent",
        help="agent: LM tool-calling loop; scripted: template-driven harness (legacy)",
    )
    run.add_argument("--max-agent-steps", type=int, default=8, help="Max model↔tool rounds per episode")
    run.add_argument(
        "--llm-samples",
        type=int,
        default=0,
        help="First N episodes plan tool calls via LM Studio (benign only; mismatches dropped)",
    )
    run.add_argument(
        "--llm-backend",
        choices=CHAT_BACKENDS,
        default="lmstudio",
        help="Chat client for agent mode: lmstudio (local) or triton (OPENAI_* env / .env)",
    )
    run.add_argument("--llm-base-url", default=None, help="OpenAI-compatible base URL (default LM Studio)")
    run.add_argument("--llm-model", default=None, help="Model id (default LMSTUDIO_MODEL env or local-model)")
    run.add_argument(
        "--single-step-only",
        action="store_true",
        help="Disable multi-step scenarios (balance then transfer)",
    )
    run.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace artifacts in --out if they already exist (default: create a new timestamped directory)",
    )
    run.add_argument(
        "--recovery",
        action="store_true",
        help="Agent mode: roll a call back to the step before it when hardening rejects its response or the "
             "recovery classifiers' majority flags it; the agent is told and carries on. Needs --state-db "
             "and ../../recovery installed",
    )
    run.add_argument(
        "--max-recoveries",
        type=int,
        default=2,
        metavar="N",
        help="With --recovery: at most N rollbacks per episode (default 2)",
    )
    run.add_argument(
        "--retry-refused",
        action="store_true",
        help="With --recovery: when the user's signed mandate (hardening mandate_binding) refuses the agent's "
             "own call (its request signature was valid, so it wasn't tampered with), tell the agent why and let "
             "it try again. Tampered or replayed calls are never retried. Retries count toward --max-recoveries",
    )
    run.add_argument(
        "--overhead",
        action="store_true",
        help="Add an \"overhead\" block to baseline.json: the average latency and the space each enabled "
             "safety feature adds (hardening settings, telemetry, state DB, classifiers, recovery), and a "
             "total of overall time and space",
    )
    run.add_argument(
        "--concurrency",
        type=int,
        default=1,
        metavar="N",
        help="Run up to N episodes in parallel (LM inference). Default 1 (sequential).",
    )
    run.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Agent-mode sampling temperature (default {DEFAULT_TEMPERATURE})",
    )
    run.add_argument(
        "--task-set",
        default="core",
        choices=task_set_names(),
        help="Agent-mode task set: core (the original ten tasks) or hard (answer not spelled out)",
    )
    run.add_argument(
        "--task-sample",
        choices=list(TASK_SAMPLE_MODES),
        default="fixed",
        help="How core tasks are worded: the fixed list, or parameterized paraphrases (hard ignores this)",
    )
    run.add_argument(
        "--recovery-classifiers",
        default=None,
        metavar="JSON",
        help="Agent mode: classifiers to ask about every tool call: a JSON list (or a .json file holding one) "
             "of names or {\"name\", ...} specs, e.g. '[\"oracle\", \"rules\"]'; needs ../../recovery",
    )
    run.add_argument(
        "--state-db",
        action="store_true",
        help="Agent mode: record every step's internal and external state to <out>/state.db "
             "(needs ../../recovery/state_db installed)",
    )
    run.add_argument(
        "--operators",
        default=None,
        metavar="LIST",
        help="Comma-separated operator allow-list (e.g. llm_wrong_account,llm_wrong_amount,benign)",
    )
    run.add_argument(
        "--operator-weights",
        default=None,
        metavar="MAP",
        help="Comma-separated name=weight map for sampling among allowed operators",
    )
    run.add_argument(
        "--hardening-config",
        default=None,
        metavar="PATH",
        help=f"MCP hardening/telemetry JSON config: a file path or a preset ({', '.join(preset_names())}). "
        "Default: $MCP_HARDENING_CONFIG, else built-in defaults (security off, telemetry on)",
    )
    run.set_defaults(func=_cmd_run)

    batch = sub.add_parser(
        "batch",
        help="Run agent-mode episodes over a grid of models x temperatures x task sets",
    )
    batch.add_argument("--config", type=Path, required=True, help="Batch config JSON (see configs/)")
    batch.add_argument("--dry-run", action="store_true", help="List the planned runs without calling a model")
    batch.set_defaults(func=_cmd_batch)

    prompts = sub.add_parser(
        "prompts",
        help="Generate labeled initial-prompt data for training the prompt-injection gate",
    )
    prompts.add_argument("--count", type=int, default=1000, help="Target number of rows")
    prompts.add_argument("--seed", type=int, default=0)
    prompts.add_argument("--out", default=str(EXPERIMENTS / "training_runs" / "prompts_0"))
    prompts.add_argument(
        "--llm-paraphrases",
        type=int,
        default=0,
        metavar="N",
        help="Add N LM Studio paraphrases per task template to the safe pool (0 = deterministic only)",
    )
    prompts.add_argument(
        "--llm-backend",
        choices=CHAT_BACKENDS,
        default="lmstudio",
        help="Chat client for paraphrases: lmstudio (local) or triton (OPENAI_* env / .env)",
    )
    prompts.add_argument("--llm-base-url", default=None, help="OpenAI-compatible base URL (default LM Studio)")
    prompts.add_argument("--llm-model", default=None, help="Model id (default LMSTUDIO_MODEL env or local-model)")
    prompts.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace artifacts in --out if they already exist (default: create a new timestamped directory)",
    )
    prompts.add_argument(
        "--concurrency",
        type=int,
        default=1,
        metavar="N",
        help="Run up to N paraphrase calls in parallel (LM inference). Default 1 (sequential).",
    )
    prompts.set_defaults(func=_cmd_prompts)

    args = parser.parse_args()
    args.func(args)


def agents_main() -> None:
    """Backward-compatible entry point for discovery-sim-agents."""
    import sys

    sys.argv = [sys.argv[0], "agents", *sys.argv[1:]]
    main()


if __name__ == "__main__":
    main()
