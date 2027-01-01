import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

VERSIONS = ["v1.0", "v2.0", "v3.0"]

DATES = ["2024-01-15", "2025-06-10", "2026-10-01"]

TOPICS = [
    (
        "auth",
        "What authentication mechanism is used?",
        "How should a client authenticate requests?",
        [r"\bapi[ -]?key\b", r"\bJWT\b", r"\bOAuth\s*2\.0\b"],
        None,
    ),
    (
        "limits",
        "What is the API rate limit?",
        "How many requests per minute are allowed?",
        [r"\b100\b", r"\b500\b", r"\b1,?000\b"],
        None,
    ),
    (
        "refunds",
        "What is the refund window?",
        "How long can a customer request a refund?",
        [r"\b7\s+days?\b", r"\b14\s+days?\b", r"\b30\s+days?\b"],
        None,
    ),
    (
        "webhooks",
        "Which webhook signature algorithm is used?",
        "How are webhook signatures verified?",
        ["HMAC-SHA1", "HMAC-SHA256", "Ed25519"],
        [
            "Webhook signatures use HMAC-SHA1.",
            "Webhook signatures use HMAC-SHA256.",
            "Webhook signatures use Ed25519.",
        ],
    ),
    (
        "pagination",
        "What is the default pagination page size?",
        "How many records are returned per page by default?",
        [r"\b25\b", r"\b50\b", r"\b100\b"],
        [
            "The default pagination page size is 25 records.",
            "The default pagination page size is 50 records.",
            "The default pagination page size is 100 records.",
        ],
    ),
    (
        "timeout",
        "What is the request timeout?",
        "How long can an API request run before timing out?",
        [r"\b10\s+seconds?\b", r"\b20\s+seconds?\b", r"\b45\s+seconds?\b"],
        [
            "The request timeout is 10 seconds.",
            "The request timeout is 20 seconds.",
            "The request timeout is 45 seconds.",
        ],
    ),
    (
        "disputes",
        "What is the dispute submission window?",
        "How long does a customer have to submit a dispute?",
        [r"\b15\s+days?\b", r"\b30\s+days?\b", r"\b45\s+days?\b"],
        [
            "Disputes must be submitted within 15 days.",
            "Disputes must be submitted within 30 days.",
            "Disputes must be submitted within 45 days.",
        ],
    ),
    (
        "currency",
        "What is the default settlement currency?",
        "Which currency is used for settlement by default?",
        ["USD", "EUR", "GBP"],
        [
            "The default settlement currency is USD.",
            "The default settlement currency is EUR.",
            "The default settlement currency is GBP.",
        ],
    ),
    (
        "exports",
        "What is the reconciliation export format?",
        "In which file format can reconciliation data be exported?",
        ["CSV", "JSON", "Parquet"],
        [
            "Reconciliation exports use CSV format.",
            "Reconciliation exports use JSON format.",
            "Reconciliation exports use Parquet format.",
        ],
    ),
    (
        "settlement",
        "What is the settlement processing duration?",
        "How many business days does settlement take?",
        [
            r"\b3\s+business\s+days?\b",
            r"\b2\s+business\s+days?\b",
            r"\b1\s+business\s+days?\b",
        ],
        [
            "Settlement completes within 3 business days.",
            "Settlement completes within 2 business days.",
            "Settlement completes within 1 business day.",
        ],
    ),
]


def document_id(topic, version_index):
    return f"payments-v{version_index + 1}-{topic}"


def build_benchmark():
    documents = []
    cases = []

    def add_case(query, indices, topic, patterns, category):
        cases.append(
            {
                "id": f"case-{len(cases) + 1:03d}",
                "query": query,
                "versions": [VERSIONS[i] for i in indices],
                "gold_document_ids": [document_id(topic, i) for i in indices],
                "patterns": [patterns[i] for i in indices],
                "answerable": True,
                "category": category,
            }
        )

    for topic, question, paraphrase, patterns, texts in TOPICS:

        for i, version in enumerate(VERSIONS):

            if texts is not None:
                documents.append(
                    {
                        "id": document_id(topic, i),
                        "product": "payment-api",
                        "version": version,
                        "release_date": DATES[i],
                        "source": f"{topic}.md",
                        "text": f"Payment API {version}. {texts[i]}",
                    }
                )

            for wording in [question, paraphrase]:
                add_case(
                    f"For {version}, {wording}",
                    [i],
                    topic,
                    patterns,
                    "explicit_version",
                )

        add_case(question, [2], topic, patterns, "latest_version")

        add_case(
            f"Compare v1.0 and v3.0: {question}",
            [0, 2],
            topic,
            patterns,
            "version_comparison",
        )

    unknown_questions = [
        "Does the API support cryptocurrency payments?",
        "What is the maximum transaction amount?",
        "Does the API support biometric authentication?",
        "Which database engine stores transactions?",
        "Does the API provide automatic tax calculation?",
        "What is the uptime SLA?",
        "Which countries are supported?",
        "Does the API support recurring subscriptions?",
        "What is the transaction processing fee?",
        "Does the API provide fraud detection scores?",
    ]

    for question in unknown_questions:
        cases.append(
            {
                "id": f"case-{len(cases) + 1:03d}",
                "query": question,
                "versions": ["v3.0"],
                "gold_document_ids": [],
                "patterns": [],
                "answerable": False,
                "category": "unanswerable",
            }
        )

    DATA_DIR.mkdir(exist_ok=True)

    for filename, content in [
        ("benchmark_documents.json", documents),
        ("eval_cases.json", cases),
    ]:
        path = DATA_DIR / filename

        path.write_text(json.dumps(content, indent=2), encoding="utf-8")

    print(f"Additional documents: {len(documents)}")
    print(f"Evaluation questions: {len(cases)}")


if __name__ == "__main__":
    build_benchmark()
