"""
RAG evaluation benchmark using RAGAS-style metrics with LLM-as-judge.

Metrics (from RAG4EIC framework):
  1. Faithfulness: |claims inferable from retrieved context| / |total claims in answer|
  2. Answer relevance: |claims correctly responded| / |claims in question|
  3. Context relevance: |relevant unique refs| / |refs retrieved|
  4. Answer correctness: qualitative (requires ground truth comparison)

Uses Gemini 2.5-flash as the judge (free tier).

Usage:
    python3 -m kb.eval.run_eval [--store-dir kb/store] [--no-llm]
"""

import argparse
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from kb.query import query_kb


# ---------------------------------------------------------------------------
# LLM-as-judge helpers
# ---------------------------------------------------------------------------

def _call_gemini_judge(prompt: str) -> str:
    """Call Gemini to judge RAG output. Returns response text."""
    import google.generativeai as genai

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return ""

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)
    return response.text.strip() if response.text else ""


def _parse_score(response: str) -> float | None:
    """Extract a numeric score (0.0–1.0) from LLM response."""
    m = re.search(r"(?:score|rating)\s*[:=]\s*([0-9]*\.?[0-9]+)", response, re.I)
    if m:
        val = float(m.group(1))
        return min(1.0, max(0.0, val))
    # Try to find bare number on its own line
    for line in response.strip().split("\n"):
        line = line.strip()
        try:
            val = float(line)
            if 0.0 <= val <= 1.0:
                return val
        except ValueError:
            continue
    return None


# ---------------------------------------------------------------------------
# RAGAS metrics
# ---------------------------------------------------------------------------

def score_faithfulness(question: str, context: str, answer: str) -> float | None:
    """Faithfulness = |claims inferable from context| / |total claims in answer|.

    Uses LLM to decompose answer into claims and check each against context.
    """
    prompt = f"""You are evaluating the faithfulness of a generated answer.

Question: {question}

Retrieved context:
{context[:3000]}

Generated answer:
{answer}

Task:
1. List all factual claims in the generated answer (number them).
2. For each claim, check if it can be inferred from the retrieved context.
3. Count: total claims, and claims supported by context.
4. Compute: faithfulness = supported_claims / total_claims.

Respond with ONLY the final line:
Score: <number between 0.0 and 1.0>"""

    response = _call_gemini_judge(prompt)
    return _parse_score(response)


def score_answer_relevance(question: str, answer: str) -> float | None:
    """Answer relevance = |claims correctly responded| / |claims in question|.

    Checks if the answer addresses all aspects of the question.
    """
    prompt = f"""You are evaluating how relevant an answer is to the question.

Question: {question}

Answer:
{answer}

Task:
1. Identify all claims/aspects requested in the question (number them).
2. Check which ones are addressed in the answer.
3. Compute: answer_relevance = addressed_claims / total_claims_in_question.

Respond with ONLY the final line:
Score: <number between 0.0 and 1.0>"""

    response = _call_gemini_judge(prompt)
    return _parse_score(response)


def score_context_relevance(question: str, results: list[dict]) -> float:
    """Context relevance = |relevant unique refs| / |refs retrieved|.

    Checks which retrieved chunks are actually relevant to the question.
    Uses keyword/source matching (no LLM needed for this one).
    """
    if not results:
        return 0.0

    relevant = 0
    for r in results:
        text = r.get("text", "").lower()
        q_words = set(question.lower().split())
        # Remove stopwords
        q_words -= {"what", "how", "is", "the", "a", "an", "for", "in", "at",
                     "was", "were", "are", "does", "do", "did", "and", "or",
                     "of", "to", "from", "with", "by", "on", "used", "done"}
        # Count how many question keywords appear in retrieved text
        matches = sum(1 for w in q_words if w in text)
        if matches >= len(q_words) * 0.3:  # at least 30% of keywords
            relevant += 1

    return relevant / len(results)


def score_answer_correctness(question: str, answer: str,
                              ground_truth: str) -> float | None:
    """Answer correctness = qualitative comparison against ground truth.

    Uses LLM to compare generated answer with known correct answer.
    """
    prompt = f"""You are evaluating the correctness of a generated answer by comparing it to the ground truth.

Question: {question}

Ground truth answer:
{ground_truth}

Generated answer:
{answer}

Task:
1. Compare the generated answer to the ground truth.
2. Check for factual accuracy, completeness, and any contradictions.
3. Score: 1.0 = fully correct and complete, 0.5 = partially correct, 0.0 = wrong or irrelevant.

Respond with ONLY the final line:
Score: <number between 0.0 and 1.0>"""

    response = _call_gemini_judge(prompt)
    return _parse_score(response)


def score_source_match(results: list[dict], expected_sources: list[str]) -> float:
    """Source match = fraction of expected sources found in retrieved results."""
    if not expected_sources:
        return 1.0
    found = 0
    for src in expected_sources:
        for r in results:
            if src in r.get("pdf", "") or src in r.get("id", ""):
                found += 1
                break
    return found / len(expected_sources)


# ---------------------------------------------------------------------------
# Generate answer from context (simulates RAG pipeline)
# ---------------------------------------------------------------------------

def generate_answer(question: str, context: str) -> str:
    """Generate an answer from retrieved context using Gemini."""
    prompt = f"""Based on the following retrieved context from physics analysis slides,
answer the question concisely. Only use information from the context.

Context:
{context[:4000]}

Question: {question}

Answer:"""

    answer = _call_gemini_judge(prompt)
    return answer if answer else "(no answer generated)"


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def run_eval(questions_path: str = "kb/eval/questions.json",
             store_dir: str = "kb/store",
             use_llm: bool = True):
    """Run RAGAS-style evaluation benchmark."""
    qpath = Path(questions_path)
    if not qpath.exists():
        print(f"Questions file not found: {qpath}")
        return

    with open(qpath) as f:
        questions = json.load(f)

    print(f"Running {len(questions)} evaluation queries")
    print(f"LLM-as-judge: {'enabled (Gemini)' if use_llm else 'disabled'}")
    print(f"{'=' * 70}\n")

    # Aggregate scores
    all_scores = {
        "faithfulness": [],
        "answer_relevance": [],
        "context_relevance": [],
        "answer_correctness": [],
        "source_match": [],
    }

    for i, q in enumerate(questions):
        question = q["question"]
        ground_truth = q.get("ground_truth", "")
        expected_sources = q.get("expected_sources", [])
        q_type = q.get("type", "mono")
        q_energy = q.get("energy")  # explicit energy or null

        energy_label = q_energy or "any"
        print(f"Q{i + 1} [{q_type}] [energy={energy_label}]: {question[:55]}...")

        # Retrieve with strict energy filtering — no broadening
        # energy=None means no filter (general questions)
        # energy="7p7" means only 7p7 results (no fallback to other energies)
        results = query_kb(question, energy=q_energy,
                           include_general=(q_energy is None),
                           include_other_energies=(q_energy is None),
                           top_k=3, store_dir=store_dir)

        if not results:
            print("  → (no results retrieved)\n")
            for key in all_scores:
                all_scores[key].append(0.0)
            continue

        # Show retrieved sources
        for r in results[:3]:
            print(f"  → {r['pdf']} p{r['page']} (dist={r['score']:.3f})")

        # Build context from retrieved chunks
        context = "\n\n---\n\n".join(
            f"[{r['pdf']} p{r['page']}]\n{r['text']}" for r in results
        )

        # Context relevance (no LLM needed)
        ctx_rel = score_context_relevance(question, results)
        all_scores["context_relevance"].append(ctx_rel)

        # Source match
        src_match = score_source_match(results, expected_sources)
        all_scores["source_match"].append(src_match)

        if use_llm:
            # Generate answer from context
            answer = generate_answer(question, context)

            # Faithfulness
            faith = score_faithfulness(question, context, answer)
            if faith is not None:
                all_scores["faithfulness"].append(faith)

            # Answer relevance
            ans_rel = score_answer_relevance(question, answer)
            if ans_rel is not None:
                all_scores["answer_relevance"].append(ans_rel)

            # Answer correctness (vs ground truth)
            if ground_truth:
                correct = score_answer_correctness(question, answer, ground_truth)
                if correct is not None:
                    all_scores["answer_correctness"].append(correct)

            print(f"  Faithfulness: {faith:.2f}" if faith else "  Faithfulness: N/A")
            print(f"  Answer relevance: {ans_rel:.2f}" if ans_rel else "  Answer relevance: N/A")
            if ground_truth and correct is not None:
                print(f"  Answer correctness: {correct:.2f}")

        print(f"  Context relevance: {ctx_rel:.2f}")
        print(f"  Source match: {src_match:.2f}")
        print()

    # Summary
    print(f"{'=' * 70}")
    print("RAGAS-STYLE EVALUATION SUMMARY")
    print(f"{'=' * 70}")
    print(f"  Questions: {len(questions)} ({sum(1 for q in questions if q.get('type')=='mono')} mono, "
          f"{sum(1 for q in questions if q.get('type')=='poly')} poly)")
    print()

    for metric, scores in all_scores.items():
        if scores:
            avg = sum(scores) / len(scores)
            print(f"  {metric:25s}: {avg:.3f}  (n={len(scores)}, "
                  f"min={min(scores):.2f}, max={max(scores):.2f})")
        else:
            print(f"  {metric:25s}: N/A")

    print()

    # Save results
    results_path = Path(questions_path).parent / "results.json"
    with open(results_path, "w") as f:
        json.dump({
            "n_questions": len(questions),
            "scores": {k: {"mean": sum(v)/len(v) if v else 0,
                           "n": len(v),
                           "values": v}
                       for k, v in all_scores.items()},
        }, f, indent=2)
    print(f"Results saved to {results_path}")


def main():
    parser = argparse.ArgumentParser(description="Run RAGAS-style KB evaluation")
    parser.add_argument("--store-dir", default="kb/store")
    parser.add_argument("--questions", default="kb/eval/questions.json")
    parser.add_argument("--no-llm", action="store_true",
                        help="Skip LLM-based metrics (faithfulness, answer relevance, correctness)")
    args = parser.parse_args()
    run_eval(questions_path=args.questions, store_dir=args.store_dir,
             use_llm=not args.no_llm)


if __name__ == "__main__":
    main()
