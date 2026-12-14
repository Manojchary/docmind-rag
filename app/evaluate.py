import argparse
import json
import re
from pathlib import Path
from app.config import settings
from app.llm import GeminiClient
from app.rag import run_rag
from app.search import bm25_search, cosine_search, reciprocal_rank_fusion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    questions = [json.loads(line) for line in (root / "data/eval/questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    docs = json.loads((root / "data/embeddings.json").read_text(encoding="utf-8"))
    vectors = {d["chunk_id"]: d.pop("embedding") for d in docs if "embedding" in d}
    client = None if args.dry_run or not questions else GeminiClient(settings.gemini_api_key, settings.chat_model, settings.embedding_model)
    hits = coverage_total = keyword_total = 0
    faithful = 0
    judged = 0
    rows = []
    for item in questions:
        if args.dry_run:
            retrieved = bm25_search(item["question"], docs, settings.top_k)
            answer = ""
        else:
            query_vector = client.embed([item["question"]], task_type="RETRIEVAL_QUERY")[0] if vectors else []
            keyword = bm25_search(item["question"], docs, settings.top_k * 3)
            semantic = cosine_search(query_vector, docs, vectors, settings.top_k * 3) if query_vector else []
            context_docs = reciprocal_rank_fusion(keyword, semantic, limit=settings.top_k)
            result = run_rag(item["question"], docs, vectors, client, settings.top_k, query_vector)
            retrieved, answer = context_docs, result["answer"]
            context = "\n\n".join(f"[{d['chunk_id']}] {d['source']} page {d['page']}: {d['text']}" for d in retrieved)
            judge_prompt = ("Judge whether the answer is supported by the provided context. Return only strict JSON with "
                            'keys "faithful" (boolean) and "reason" (string).\n\n'
                            f"Question: {item['question']}\nAnswer: {answer}\nContext:\n{context}")
            judged += 1
            try:
                raw = client.answer(judge_prompt)
                match = re.search(r"\{.*\}", raw, re.S)
                verdict = json.loads(match.group(0)) if match else {}
                faithful += verdict.get("faithful") is True
            except (ValueError, TypeError):
                pass
        hit = any(d["source"] == item["expected_source"] for d in retrieved)
        keywords = item["expected_keywords"]
        coverage = sum(k.lower() in answer.lower() for k in keywords) / len(keywords) if keywords else 0
        hits += hit
        keyword_total += coverage
        coverage_total += 1
        rows.append({"question": item["question"], "hit": hit, "keyword_coverage": coverage})
    report = {"retrieval_hit_rate": hits / coverage_total if coverage_total else None, "keyword_coverage": keyword_total / coverage_total if coverage_total else None, "faithfulness": faithful / judged if judged else None}
    (root / "eval").mkdir(exist_ok=True)
    (root / "eval/results.json").write_text(json.dumps({"metrics": report, "questions": rows}, indent=2), encoding="utf-8")
    (root / "eval/report.md").write_text("# Evaluation report\n\nMetrics are computed by running `python -m app.evaluate`.\n\n```json\n" + json.dumps(report, indent=2) + "\n```\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
