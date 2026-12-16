"""Layer 4: an LLM reviewer for the exceptions only, through the Claude API.

Design rules (this is the point of the layer):
  1. The LLM never calculates or checks the numbers. Layers 1-3 already did that, deterministically.
  2. It only sees the flagged findings plus the input tables, and must answer from them.
  3. It returns structured JSON (likely root cause, data vs. calculation, next step), so the
     output can be validated and logged instead of being free text.
  4. A deterministic guard checks every number in its answer against the data it was given.
     A number that appears nowhere in the context marks that explanation as UNVERIFIED.

Needs: pip install anthropic ; export ANTHROPIC_API_KEY=...
"""
import json
import os
import re

MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")

SYSTEM = """You review exceptions flagged by an automated checker on bank stress-test outputs.
Use ONLY the findings and tables provided. Do not compute new figures or estimate values.
If the data does not show the cause, say "cause not determinable from data".
Return only a JSON list. One object per root cause (group findings that share one cause):
{"finding_ids": [ints], "likely_cause": str, "type": "input data" | "calculation" | "reporting" | "unclear",
 "evidence": str (quote figures exactly as they appear in the data), "next_step": str}"""


def build_context(findings, portfolio, scenarios, capital, commentary=""):
    lines = ["FINDINGS"]
    lines += [f"[{i}] {f.layer} {f.check}: {f.detail}" for i, f in enumerate(findings)]
    lines += ["", "PORTFOLIO INPUTS", portfolio.drop(columns=["unemp_beta", "hpi_lgd"]).round(6).to_csv(index=False)]
    lines += ["SCENARIOS", scenarios.to_csv(index=False)]
    lines += ["CAPITAL OUTPUT", capital.round(4).to_csv(index=False)]
    lines += ["COMMENTARY (the text the findings refer to)", commentary]
    return "\n".join(lines)


def number_guard(answer_text, context):
    """Every number the LLM writes must appear in the data it was shown."""
    num = r"\d+(?:\.\d+)?"
    strip = lambda t: re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)   # read "1,234" as 1234
    # the context mixes CSV commas and thousands separators, so accept either reading of it
    known = set(re.findall(num, context)) | set(re.findall(num, strip(context)))
    used = re.findall(num, strip(answer_text))
    # small whole numbers (finding ids, quarter numbers) are allowed
    return sorted({n for n in used if n not in known and not (n.isdigit() and int(n) <= 20)})


def review(findings, portfolio, scenarios, capital, commentary="", client=None):
    if not findings:
        return []
    context = build_context(findings, portfolio, scenarios, capital, commentary)
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    msg = client.messages.create(
        model=MODEL, max_tokens=8000, system=SYSTEM,
        messages=[{"role": "user", "content": context}],
    )
    # the response can start with a "thinking" block: keep only the text blocks
    raw = "".join(b.text for b in msg.content if b.type == "text")
    try:
        items = json.loads(raw[raw.index("["): raw.rindex("]") + 1])
    except ValueError:
        return [{"likely_cause": "LLM output was not valid JSON; see raw text", "raw": raw, "status": "REJECTED"}]

    for it in items:
        unknown = number_guard(json.dumps(it), context)
        it["status"] = "UNVERIFIED (numbers not in data: " + ", ".join(unknown) + ")" if unknown else "numbers verified"
    return items
