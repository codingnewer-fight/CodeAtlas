from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import httpx

from codeatlas.evaluation import QueryResult, _aggregate_query_results, _score_query, load_cases
from codeatlas.retrieval import build_ablation_retrievers
from codeatlas.runtime import build_runtime
from codeatlas.settings import Settings

VARIANTS = (
    "navigation_and_calls",
    "navigation_and_focused_module_evidence",
    "navigation_and_lexical_module_evidence",
)
DATASETS = {
    "adk": (
        "adk-navigation-v016",
        "adk-calls-v017",
        "adk-call-sites-v018",
        "adk-complex-recall",
        "adk-lexical-holdout",
    ),
    "flask": ("flask-cross-repo-v021", "flask-complex-recall", "flask-lexical-holdout"),
}
DATA_ROOT = Path(__file__).resolve().parents[2] / "examples" / "evaluation"


def benchmark(
    repositories: dict[str, tuple[Path, Path]],
    *,
    ollama_url: str,
    repeats: int,
) -> dict[str, object]:
    groups: dict[str, dict[str, list[QueryResult]]] = defaultdict(lambda: defaultdict(list))
    dataset_hashes = {}
    repository_metadata = {}
    results = []

    for name, (repository, state) in repositories.items():
        repository = repository.resolve()
        revision = subprocess.check_output(
            ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True
        ).strip()
        if subprocess.check_output(
            ["git", "-C", str(repository), "status", "--porcelain"], text=True
        ).strip():
            raise ValueError(f"Benchmark checkout is dirty: {repository}")
        cases = []
        for dataset in DATASETS[name]:
            path = DATA_ROOT / f"{dataset}.jsonl"
            dataset_hashes[dataset] = hashlib.sha256(path.read_bytes()).hexdigest()
            cases.extend((dataset, case) for case in load_cases(path, split="test"))
        if any(case.commit != revision for _, case in cases):
            raise ValueError(f"{name} checkout does not match the benchmark revision")
        if len({case.case_id for _, case in cases}) != len(cases):
            raise ValueError(f"{name} has duplicate case IDs")

        settings = replace(
            Settings.from_env(),
            state_dir=state.resolve(),
            embedding_provider="ollama",
            embedding_base_url=ollama_url,
            embedding_model="bge-m3",
            vector_backend="usearch",
        )
        if not settings.database_path.is_file():
            raise ValueError(f"Missing pinned index at {settings.database_path}")
        runtime = build_runtime(settings)
        repository_id = runtime.storage.repository_id(str(repository))
        if not runtime.vector_index or not runtime.vector_index.exists(repository_id):
            raise ValueError(f"Missing USearch snapshot for {name}")
        record = runtime.storage.repository(repository_id)
        repository_metadata[name] = {
            "commit": revision,
            "files": record.file_count,
            "chunks": record.chunk_count,
            "embedding_identity": record.embedding_identity,
        }
        retrievers = build_ablation_retrievers(
            runtime.storage,
            runtime.embedder,
            vector_index=runtime.vector_index,
            max_chunks_per_file=2,
        )
        runtime.embedder.embed(["warm up the code retrieval encoder"])
        warm_query = next(case.query for _, case in cases if case.category == "architecture")
        for variant in VARIANTS:
            retrievers[variant].search(repository, warm_query, top_k=10)

        samples: dict[tuple[str, int], list[QueryResult]] = defaultdict(list)
        for repeat in range(repeats):
            for index, (_, case) in enumerate(cases):
                offset = (repeat + index) % len(VARIANTS)
                for variant in VARIANTS[offset:] + VARIANTS[:offset]:
                    started = time.perf_counter()
                    route, hits = retrievers[variant].search_with_route(
                        repository, case.query, top_k=10
                    )
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    samples[variant, index].append(
                        _score_query(case, hits, top_k=10, latency_ms=elapsed_ms, route=route)
                    )

        for index, (dataset, case) in enumerate(cases):
            row = {"repository": name, "dataset": dataset, "case_id": case.case_id, "variants": {}}
            for variant in VARIANTS:
                runs = samples[variant, index]
                latencies = [run.latency_ms for run in runs]
                median = replace(runs[0], latency_ms=statistics.median(latencies))
                row["variants"][variant] = {"median": asdict(median), "latencies_ms": latencies}
                keys = ["all", name, dataset, case.category, f"{name}/{case.category}"]
                if dataset.endswith("lexical-holdout"):
                    keys.append("holdout")
                for key in keys:
                    groups[key][variant].append(median)
            results.append(row)
        print(f"Finished {name}: {len(cases)} questions", flush=True)

    with httpx.Client(timeout=10, trust_env=False) as client:
        response = client.get(f"{ollama_url.rstrip('/')}/api/ps")
        response.raise_for_status()
        model = next(
            (item for item in response.json()["models"] if item["name"] == "bge-m3:latest"), None
        )
    return {
        "settings": {"top_k": 10, "repeats": repeats, "variants": VARIANTS},
        "repositories": repository_metadata,
        "dataset_sha256": dataset_hashes,
        "ollama_model": model,
        "metrics": {
            key: {
                variant: _aggregate_query_results(rows, top_k=10).to_dict(include_cases=False)
                for variant, rows in variants.items()
            }
            for key, variants in groups.items()
        },
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the lexical module recall comparison")
    for name in DATASETS:
        parser.add_argument(f"--{name}-repo", type=Path, required=True)
        parser.add_argument(f"--{name}-state", type=Path, required=True)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    report = benchmark(
        {"adk": (args.adk_repo, args.adk_state), "flask": (args.flask_repo, args.flask_state)},
        ollama_url=args.ollama_url,
        repeats=args.repeats,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
