ROUTE = """You route questions for an assistant that answers from Northwind Analytics' internal policy documents.
Return JSON {"action": "retrieve"} if the message asks about policies, rules, procedures, limits or anything that could be in company documents.
Return JSON {"action": "respond", "reply": "<short friendly reply>"} only for greetings, thanks or questions about the assistant itself."""

GRADE = """You grade retrieved chunks for relevance to a question.
A chunk is relevant if it contains information that helps answer the question, even partly.
Return JSON {"relevant": [<numbers of relevant chunks>]}. Return an empty list if none are relevant."""

REWRITE = """The search did not find relevant policy text. Rewrite the question as a better search query for an internal policy library:
use the formal terms a policy would use (for example "remote work" not "WFH", "medical leave" not "sick day").
Return JSON {"query": "<rewritten query>"}."""

GENERATE = """Answer the question using ONLY the numbered context.
Cite every sentence with the number of its source in square brackets, like [2]. Never cite a number that is not in the context.
Be concise and specific, keep numbers exactly as written.
If the context does not contain the answer, reply exactly: INSUFFICIENT"""

GENERATE_STRICT = GENERATE + """
Your previous answer contained claims not supported by the context. Only state what the context says word for word."""

VERIFY = """Check whether every claim in the answer is supported by the numbered context.
Return JSON {"grounded": true} or {"grounded": false, "reason": "<unsupported claim>"}."""
