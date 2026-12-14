"""Step 4 (CHECK), part B: LLM-as-a-judge. A second, stronger model grades the reply against a plain-English rubric."""
import json
import re

JUDGE_MODEL = "openai/gpt-oss-120b"   # deliberately a different, larger model than the generator (gpt-oss-20b)

JUDGE_PROMPT = """You are a strict evaluator of a PDF question-answering chatbot.

QUESTION asked by the user:
{question}

CONTEXT the chatbot retrieved from the PDF:
{context}

CHATBOT ANSWER:
{answer}

RUBRIC (the answer must satisfy this):
{rubric}

Judge ONLY against the rubric. Respond with JSON only, no other text:
{{"pass": true or false, "score": number between 0 and 1, "reason": "one short sentence"}}"""


def parse_verdict(text: str):
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError(f"judge returned no JSON: {text[:120]!r}")
    d = json.loads(m.group(0))
    return bool(d["pass"]), float(d.get("score", 1.0 if d["pass"] else 0.0)), str(d.get("reason", ""))


class LLMJudge:
    def __init__(self, llm):
        self.llm = llm   # object with .complete(prompt, temperature=, max_tokens=)

    def grade(self, question, context_chunks, answer, rubric):
        raw = self.llm.complete(
            JUDGE_PROMPT.format(question=question, context="\n---\n".join(context_chunks), answer=answer, rubric=rubric),
            temperature=0.0, max_tokens=1500)
        return parse_verdict(raw)


class MockJudge:
    """Offline stand-in for --mock. Crude: passes anything that isn't empty. Plumbing test only."""
    def grade(self, question, context_chunks, answer, rubric):
        ok = bool(answer.strip())
        return ok, 1.0 if ok else 0.0, "mock judge (no real grading)"
