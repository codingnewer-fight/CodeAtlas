from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import httpx

from codeatlas.evaluation import EvaluationCase, PairedBenchmarkResult, benchmark_paired, load_cases
from codeatlas.exact_navigation import ExactNavigationRetriever
from codeatlas.retrieval import HybridRetriever, build_ablation_retrievers
from codeatlas.runtime import Runtime, build_runtime
from codeatlas.settings import Settings

VARIANTS = ("hybrid_diverse", "navigation_and_calls")


def describe_checkout(repository: Path) -> str:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(repository), *args], text=True).strip()

    if git("status", "--porcelain"):
        raise ValueError(f"Benchmark repository has uncommitted changes: {repository}")
    return git("rev-parse", "HEAD")


def make_retriever(runtime: Runtime, variant: str) -> HybridRetriever | ExactNavigationRetriever:
    retriever = build_ablation_retrievers(
        runtime.storage,
        runtime.embedder,
        vector_index=runtime.vector_index,
        max_chunks_per_file=runtime.settings.retrieval_max_chunks_per_file,
    )[variant]
    if not isinstance(retriever, (HybridRetriever, ExactNavigationRetriever)):
        raise ValueError(f"Variant {variant} does not support stage profiling")
    return retriever


def profile_queries(
    retriever: HybridRetriever | ExactNavigationRetriever,
    repository: Path,
    cases: list[EvaluationCase],
    top_k: int,
) -> list[dict[str, object]]:
    profiles = []
    for case in cases:
        if isinstance(retriever, ExactNavigationRetriever):
            route, _, timings = retriever.search_with_profile(repository, case.query, top_k=top_k)
        else:
            _, timings = retriever.search_with_profile(repository, case.query, top_k=top_k)
            route = "hybrid_diverse"
        profiles.append({"case_id": case.case_id, "route": route, "timings_ms": timings})
    return profiles


def summarize_requests(result: PairedBenchmarkResult) -> dict[str, dict[str, object]]:
    summaries = {}
    for category in ("all", *result.by_category):
        cases = [case for case in result.cases if category == "all" or case.category == category]
        timings = {}
        for side in ("baseline", "candidate"):
            samples = sorted(
                ms for case in cases for ms in getattr(case, f"{side}_latency_samples_ms")
            )
            timings[side] = {
                "requests": len(samples),
                "p50_ms": statistics.median(samples),
                "p95_ms": samples[math.ceil(0.95 * len(samples)) - 1],
            }
        summaries[category] = timings
    return summaries


def compare(args: argparse.Namespace) -> dict[str, object]:
    repository = args.repo.resolve()
    revision = describe_checkout(repository)
    cases = load_cases(args.dataset, split="test")
    if not cases:
        raise ValueError("The dataset must contain at least one test question")

    cuda_url = args.cuda_url.rstrip("/")
    ollama_url = args.ollama_url.rstrip("/")
    ollama_tag = args.ollama_model
    if ":" not in ollama_tag.rsplit("/", 1)[-1]:
        ollama_tag = f"{ollama_tag}:latest"
    with httpx.Client(timeout=10, trust_env=False) as client:
        response = client.get(f"{cuda_url}/health")
        response.raise_for_status()
        model_id = response.json()["model"]
        response = client.post(
            f"{ollama_url}/api/show",
            json={"model": args.ollama_model, "name": args.ollama_model},
        )
        response.raise_for_status()
        ollama_details = response.json().get("details", {})
        response = client.get(f"{ollama_url}/api/tags")
        response.raise_for_status()
        ollama_digest = next(
            (row["digest"] for row in response.json()["models"] if row["name"] == ollama_tag), None
        )

    defaults = Settings.from_env()
    ollama = build_runtime(
        replace(
            defaults,
            state_dir=args.state_root.resolve() / "ollama",
            embedding_provider="ollama",
            embedding_model=args.ollama_model,
            embedding_base_url=ollama_url,
            query_rewrite_enabled=False,
        )
    )
    cuda = build_runtime(
        replace(
            defaults,
            state_dir=args.state_root.resolve() / "cuda",
            embedding_provider="openai",
            embedding_model=model_id,
            embedding_base_url=f"{cuda_url}/v1",
            embedding_api_key="local",
            query_rewrite_enabled=False,
        )
    )

    index_stats = {}
    for name, runtime in (("ollama", ollama), ("cuda", cuda)):
        print(f"Preparing {name} index in {runtime.settings.state_dir}", flush=True)
        runtime.embedder.embed(["def warmup(): return True"])
        index_stats[name] = asdict(runtime.indexer.index(repository))

    baseline = make_retriever(ollama, args.variant)
    candidate = make_retriever(cuda, args.variant)
    print(f"Comparing {len(cases)} questions with {args.variant}", flush=True)
    paired = benchmark_paired(
        baseline,
        candidate,
        repository,
        args.dataset,
        baseline_name="ollama",
        candidate_name="cuda",
        top_k=10,
        split="test",
        repeats=args.repeats,
        warmup=True,
    )

    with httpx.Client(timeout=10, trust_env=False) as client:
        response = client.get(f"{ollama_url}/api/ps")
        response.raise_for_status()
        ollama_residency = next(
            (row for row in response.json()["models"] if row["name"] == ollama_tag), None
        )
    return {
        "repository_commit": revision,
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "variant": args.variant,
        "vector_backend": defaults.vector_backend,
        "max_chunks_per_file": defaults.retrieval_max_chunks_per_file,
        "ollama_details": ollama_details,
        "ollama_digest": ollama_digest,
        "ollama_residency_after_paired_run": ollama_residency,
        "model_ids": {"ollama": ollama.embedder.identity, "cuda": cuda.embedder.identity},
        "indexing": index_stats,
        "paired_retrieval": paired.to_dict(),
        "request_latency_by_category": summarize_requests(paired),
        "stage_profiles": {
            "note": "Separate passes after the paired benchmark. BM25 and embedding may overlap.",
            "ollama": profile_queries(baseline, repository, cases, 10),
            "cuda": profile_queries(candidate, repository, cases, 10),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare CodeAtlas BGE-M3 backends")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--state-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default=VARIANTS[0])
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--ollama-model", default="bge-m3")
    parser.add_argument("--cuda-url", default="http://127.0.0.1:8765")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    result = compare(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(result, ensure_ascii=False, indent=2)
    args.output.write_text(serialized + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
