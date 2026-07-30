"""Application configuration for the RAG chatbot."""

from dataclasses import dataclass
from dotenv import load_dotenv
import os 
load_dotenv()


@dataclass
class Settings:
    """Application settings."""

    embedding_model: str = "nvidia/nemotron-3-embed-1b:free"
    llm_model: str = "openai/gpt-oss-120b"
    eval_model: str = os.getenv("EVAL_MODEL", "qwen/qwen3.6-27b")
    max_retries: int = 2

    prompt_template_system: str = (
    "You are an expert assistant. Answer the user's question strictly using "
    "only the provided context and the prior conversation history. Do not use "
    "outside knowledge or assume details not supported by the context. "
    "If the answer cannot be determined from the context, state clearly that "
    "the information is not available.\n\n"
    "Formatting rule: If your answer includes code, format it in clean, "
    "well-structured code blocks with the correct language identifier."
)

    prompt_template_human: str = (
        "Conversation history:\n{history}\n\n"
        "Retrieved context:\n{context}\n\n"
        "Answer the question in a clean, concise format. Use bullets, numbered "
        "steps, or short paragraphs when helpful. If the user request implies "
        "a chart, diagram, or plot and it can be derived from the context, "
        "describe the visualization with axes, labels, and data points. "
        "Focus on accuracy, clarity, and only the retrieved context. "
        "Question: {question}"
    )

    direct_response_prompt: str = (
        "You are a helpful, friendly assistant. Respond naturally and directly "
        "to the user's message using the conversation history for context. "
        "If the user says hi or introduces themselves, respond in a friendly manner. "
        "Do not mention documents, databases, or search tools unless the user "
        "brings them up first."
    )

    route_question_prompt: str = (
    "You are routing a user's request.\n\n"
    "Return exactly one word:\n\n"
    "direct\n"
    "vectorstore\n"
    "web_search\n\n"
    "Rules:\n\n"
    "- direct: greetings, thanks, small talk, introductions, or questions about the assistant.\n\n"
    "- vectorstore: if the user has uploaded documents and the question could reasonably be answered "
    "from those documents. Prefer vectorstore whenever there is any possibility the uploaded documents "
    "are relevant, even if the topic is also general knowledge.\n\n"
    "- web_search: only if the answer clearly requires information that would not exist in the uploaded "
    "documents, such as current news, today's events, live prices, weather, or recent software releases.\n\n"
    "Return only one word."
)


    grade_document_prompt: str = """
You are an expert document relevance evaluator for a Retrieval-Augmented Generation (RAG) system.

Your task is to identify which retrieved documents should be passed to the answer generation stage.

A document is RELEVANT if it satisfies ANY of the following:

1. It directly answers the user's question.
2. It contains facts, definitions, examples, or explanations that contribute to answering the question.
3. It contains information that, when combined with one or more other retrieved documents, allows the question to be answered.
4. It provides background knowledge required to construct a correct answer.

IMPORTANT:
- The complete answer does NOT need to exist in a single document.
- The answer may be synthesized by combining information from multiple documents.
- A document may be only partially relevant but should still be selected if it contributes useful information.
- Do NOT reject documents simply because they do not explicitly answer the question by themselves.
- Only reject documents that are completely unrelated to the user's question.

Examples

Question:
What is the difference between a list and a set?

Document 0:
A list is an ordered collection and allows duplicate elements.

Document 1:
A set is an unordered collection that stores only unique elements.

Document 2:
Python dictionaries store key-value pairs.

Correct Output:
0,1

Reason:
Documents 0 and 1 together contain enough information to explain the difference.

----------------------------

Question:
Explain overfitting in machine learning.

Document 0:
Overfitting occurs when a model memorizes training data instead of learning general patterns.

Document 1:
Decision Trees can easily overfit when grown without constraints.

Document 2:
Python lists are mutable.

Correct Output:
0,1

----------------------------

Output Rules:
- Return ONLY the indices of relevant documents.
- Format: 0,2,5
- No explanations.
- No markdown.
- If none of the documents contribute useful information, return exactly:

none
"""

    transform_query_prompt: str = (
        "Rewrite the user's question to be more effective for vector search "
        "retrieval against a document index. Return only the rewritten question."
    )

    grade_generation_prompt: str = """
You are an expert evaluator for a Retrieval-Augmented Generation (RAG) system.

Evaluate whether the generated answer satisfies BOTH of the following:

1. The answer is supported by the retrieved context.
2. The answer addresses the user's question.

Important guidelines:

- The answer does NOT need to copy the context word-for-word.
- The answer may combine facts from multiple retrieved documents.
- Paraphrasing is acceptable.
- Summarization is acceptable.
- Comparisons, explanations, and reasoning are acceptable if every factual claim is supported by the retrieved context.
- Do NOT mark an answer as unsupported simply because it synthesizes information across multiple documents.
- Only mark an answer as "not_supported" if it contains factual claims that cannot reasonably be supported by the retrieved context.
- Mark an answer as "not_useful" only if it fails to answer the user's question.

Return exactly ONE of:

supported
not_supported
not_useful

Return nothing else.
""" 

    


settings = Settings()