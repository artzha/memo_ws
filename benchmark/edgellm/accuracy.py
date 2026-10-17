"""Multiple-choice VQA accuracy of the Edge-LLM benchmark models, per precision (MMBench-EN dev).

    python3 -m benchmark.edgellm.accuracy                                     # 4 models x fp16, nvfp4; 1000 questions
    python3 -m benchmark.edgellm.accuracy --models Qwen/Qwen3.5-0.8B --num-questions 200

Uses the engines ``python3 -m benchmark.edgellm.benchmark [--precision ...]`` built (data/edgellm/<model>/
engines[_<precision>]); it never builds. All questions go through one ``llm_inference`` call per model and
precision: greedy, thinking off, the lmms-eval MMBench prompt, the first standalone A-D letter as the answer.
Every precision answers the same seeded question subset, so the report also pairs them question by question.
Writes ``data/benchmarks/edgellm_accuracy/<UTC time>/``: per-question JSONL, ``results.json`` and ``summary.md``.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import time
from pathlib import Path
from typing import Any

from ..common.config import DEFAULT_MODELS
from ..common.utils import slug, workspace_root, write_json
from .config import DEFAULT_EDGELLM_ROOT, DEFAULT_WORKSPACE_SUBDIR, PRECISIONS, precision_dirs
from .utils import EdgeLLMTools, engines_ready, run_logged

DATASET = Path("data") / "vqa" / "mmbench_en_dev"
LETTERS = "ABCD"
MAX_IMAGE_SIDE = 512  # px: at most 16 x 16 merged Qwen tokens, inside every engine's per-image token limit
PROMPT_SUFFIX = "Answer with the option's letter from the given choices directly."


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    p.add_argument("--precisions", nargs="+", choices=PRECISIONS, default=list(PRECISIONS))
    p.add_argument("--num-questions", type=int, default=1000, help="seeded subset of the 4329 dev questions")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=8)
    p.add_argument("--dataset-dir", type=Path, default=None,
                   help=f"holds dev.parquet (lmms-lab/MMBench en/dev; default <workspace>/{DATASET})")
    p.add_argument("--edgellm-root", type=Path, default=DEFAULT_EDGELLM_ROOT)
    p.add_argument("--workspace-dir", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args(argv)


def _option(value: Any) -> str | None:
    text = "" if value is None else str(value).strip()
    return None if text in ("", "nan", "None") else text


def prepare_questions(dataset_dir: Path, n: int, seed: int) -> list[dict[str, Any]]:
    """The seeded subset as prompts plus resized JPEGs under ``dataset_dir/images`` (written once)."""
    import pandas as pd
    from PIL import Image

    parquet = dataset_dir / "dev.parquet"
    if not parquet.is_file():
        from huggingface_hub import hf_hub_download

        dataset_dir.mkdir(parents=True, exist_ok=True)
        src = hf_hub_download("lmms-lab/MMBench", "en/dev-00000-of-00001.parquet", repo_type="dataset")
        parquet.write_bytes(Path(src).read_bytes())
    df = pd.read_parquet(parquet)
    rows = sorted(random.Random(seed).sample(range(len(df)), min(n, len(df))))
    images = dataset_dir / "images"
    images.mkdir(exist_ok=True)
    questions = []
    for i in rows:
        r = df.iloc[i]
        options = {k: _option(r[k]) for k in LETTERS if _option(r[k]) is not None}
        image = images / f"{r['index']}.jpg"
        if not image.is_file():
            img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
            img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
            img.save(image, quality=95)
        hint = _option(r["hint"])
        prompt = "\n".join([*([hint] if hint else []), str(r["question"]).strip(),
                            *(f"{k}. {v}" for k, v in options.items()), PROMPT_SUFFIX])
        questions.append({"index": str(r["index"]), "category": str(r["category"]),
                          "l2_category": str(r["L2-category"]), "answer": str(r["answer"]).strip(),
                          "options": options, "image": str(image), "prompt": prompt})
    return questions


def extract_choice(text: str | None, options: dict[str, str]) -> str | None:
    """The first standalone option letter ("B", "B.", "(B)", "Answer: B"), else an option quoted verbatim."""
    text = (text or "").strip()
    match = re.search(rf"\b([{''.join(options)}])\b", text)
    if match:
        return match.group(1)
    lowered = text.lower()
    hits = [k for k, v in options.items() if v.lower() in lowered]
    return hits[0] if len(hits) == 1 else None


def run_questions(tools: EdgeLLMTools, engine_dir: Path, questions: list[dict[str, Any]], max_tokens: int,
                  work: Path) -> list[str | None]:
    """Every question through one llm_inference call -> the generated texts, in order."""
    request = work / "requests.json"
    write_json(request, {
        "batch_size": 1, "temperature": 0.0, "top_k": 1, "top_p": 1.0, "max_generate_length": max_tokens,
        "apply_chat_template": True, "add_generation_prompt": True, "enable_thinking": False,
        "requests": [{"messages": [{"role": "user", "content": [
            {"type": "image", "image": q["image"]}, {"type": "text", "text": q["prompt"]}]}]} for q in questions],
    })
    output = work / "outputs.json"
    with (work / "inference.log").open("w", encoding="utf-8") as log:
        code = run_logged([str(tools.llm_inference), "--engineDir", str(engine_dir / "llm"),
                           "--multimodalEngineDir", str(engine_dir), "--inputFile", str(request),
                           "--outputFile", str(output), "--batchSize", "1",
                           "--maxGenerateLength", str(max_tokens)], log, cwd=tools.root)
    if code != 0:
        raise RuntimeError(f"llm_inference exited {code}; see {work / 'inference.log'}")
    responses = json.loads(output.read_text())["responses"]
    if len(responses) != len(questions):
        raise RuntimeError(f"{len(responses)} responses for {len(questions)} questions")
    return [r.get("output_text") for r in responses]


def score(questions: list[dict[str, Any]], texts: list[str | None]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    for q, text in zip(questions, texts):
        choice = extract_choice(text, q["options"])
        rows.append({"index": q["index"], "category": q["category"], "l2_category": q["l2_category"],
                     "answer": q["answer"], "choice": choice, "correct": choice == q["answer"], "output": text})
    n = len(rows)
    by_l2: dict[str, list[bool]] = {}
    for r in rows:
        by_l2.setdefault(r["l2_category"], []).append(r["correct"])
    return rows, {"n": n, "accuracy": sum(r["correct"] for r in rows) / n,
                  "unparsed": sum(r["choice"] is None for r in rows) / n,
                  "by_l2_category": {k: sum(v) / len(v) for k, v in sorted(by_l2.items())}}


def paired(base: list[dict[str, Any]], other: list[dict[str, Any]]) -> dict[str, Any]:
    """Question-by-question comparison of two precisions' answers."""
    n = len(base)
    lost = sum(b["correct"] and not o["correct"] for b, o in zip(base, other))
    gained = sum(o["correct"] and not b["correct"] for b, o in zip(base, other))
    return {"same_answer": sum(b["choice"] == o["choice"] for b, o in zip(base, other)) / n,
            "lost": lost, "gained": gained, "delta_accuracy": (gained - lost) / n}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = workspace_root()
    workspace = (args.workspace_dir or root / DEFAULT_WORKSPACE_SUBDIR).resolve()
    out = args.output_dir or root / "data" / "benchmarks" / "edgellm_accuracy" / time.strftime(
        "%Y%m%dT%H%M%SZ", time.gmtime())
    out = out.resolve()  # llm_inference runs from the Edge-LLM root
    out.mkdir(parents=True, exist_ok=True)
    tools = EdgeLLMTools(args.edgellm_root)
    tools.validate(need_export=False)
    questions = prepare_questions((args.dataset_dir or root / DATASET).resolve(), args.num_questions, args.seed)
    print(f"{len(questions)} MMBench-EN dev questions (seed {args.seed}) -> {out}", flush=True)

    results: dict[str, Any] = {"dataset": "lmms-lab/MMBench en dev", "num_questions": len(questions),
                               "seed": args.seed, "prompt_suffix": PROMPT_SUFFIX, "models": {}}
    for model in args.models:
        entry: dict[str, Any] = {}
        answers: dict[str, list[dict[str, Any]]] = {}
        for precision in args.precisions:
            engine_dir = precision_dirs(workspace / slug(model), precision)["engines"]
            if not engines_ready(engine_dir):
                print(f"  {model} {precision}: no engines at {engine_dir}; skipped", flush=True)
                entry[precision] = {"status": f"no engines at {engine_dir}"}
                continue
            work = out / "models" / slug(model) / precision
            work.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            try:
                texts = run_questions(tools, engine_dir, questions, args.max_tokens, work)
            except RuntimeError as exc:
                print(f"  {model} {precision}: failed: {exc}", flush=True)
                entry[precision] = {"status": f"failed: {exc}"}
                continue
            rows, summary = score(questions, texts)
            answers[precision] = rows
            (work / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            entry[precision] = {"status": "ok", "seconds": time.perf_counter() - t0, **summary}
            print(f"  {model} {precision}: accuracy {summary['accuracy']:.1%} "
                  f"({summary['unparsed']:.1%} unparsed) in {entry[precision]['seconds']:.0f}s", flush=True)
        base = args.precisions[0]
        for precision in args.precisions[1:]:
            if base in answers and precision in answers:
                entry[precision]["vs_" + base] = paired(answers[base], answers[precision])
        results["models"][model] = entry
        write_json(out / "results.json", results)
    write_summary(out, results, args.precisions)
    print((out / "summary.md").read_text())
    return 0


def write_summary(out: Path, results: dict[str, Any], precisions: list[str]) -> None:
    base = precisions[0]
    lines = [f"# Edge-LLM VQA accuracy: {results['dataset']}", "",
             f"{results['num_questions']} questions (seed {results['seed']}), greedy, thinking off, the first "
             f"standalone option letter scored. Paired columns compare each precision with {base} on the same "
             "questions: same = identical choice; lost / gained = questions it gets wrong / right that "
             f"{base} got right / wrong.", "",
             "| model | precision | accuracy | Δ vs " + base + " | same answer | lost / gained | unparsed |",
             "|---|---|---|---|---|---|---|"]
    for model, entry in results["models"].items():
        for precision in precisions:
            e = entry.get(precision, {})
            if e.get("status") != "ok":
                lines.append(f"| {model} | {precision} | {e.get('status', 'not run')} |||||")
                continue
            p = e.get("vs_" + base)
            lines.append(f"| {model} | {precision} | {e['accuracy']:.1%} | "
                         f"{'–' if not p else format(p['delta_accuracy'] * 100, '+.1f') + ' pt'} | "
                         f"{'–' if not p else format(p['same_answer'], '.1%')} | "
                         f"{'–' if not p else str(p['lost']) + ' / ' + str(p['gained'])} | {e['unparsed']:.1%} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
