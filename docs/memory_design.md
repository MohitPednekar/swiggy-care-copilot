# Conversation Memory Design

## 1. Overview

The Swiggy Care Copilot implements a hybrid conversation memory system to maintain useful customer context across multiple interactions.

It combines three memory mechanisms:

1. Short-term conversation buffer.
2. Key-fact memory.
3. Long-term semantic vector memory.

The implementation is available in `src/memory.py`.

## 2. Short-Term Conversation Buffer

The conversation buffer stores user messages and assistant responses in chronological order.

Each entry contains:
- Conversation turn number.
- Message role (`user` or `assistant`).
- Message text.

The system builds recent conversation context using a maximum budget of 150 approximate whitespace-separated tokens.

Older messages can be excluded from the recent-history view when the context budget is reached. They remain available in vector memory and extracted key facts.

## 3. Key-Fact Memory

Important customer information is extracted from user messages and stored as key-value pairs.

Currently supported facts:

| Key | Example |
|---|---|
| Name | Aarav |
| City | Pune |
| Last order ID | ORD000266 |

The `get()` method retrieves saved facts and supports a default value when a key is unavailable.

## 4. Semantic Vector Memory

The system uses the Sentence Transformers `all-MiniLM-L6-v2` model to convert customer messages into numerical embeddings.

Each stored vector memory contains:
- Conversation turn number.
- Original user message.
- Normalized embedding vector.

When a new query arrives, the system generates its embedding and calculates cosine similarity against earlier stored user messages.

The most relevant results are returned using the `recall(query, k=2)` method.

A minimum similarity threshold of 0.15 filters weak matches. The current user message is excluded from earlier-memory retrieval.

## 5. Context Construction

The `build_context()` method combines:

- Extracted key facts.
- Recent conversation history.
- Semantically recalled earlier messages.
- Similarity scores for retrieved memories.

This context helps the agent answer follow-up questions even when the original message is no longer present in the recent-history view.

## 6. Validation Results

The memory system was evaluated using a 12-turn customer conversation.

| Validation | Result |
|---|---|
| Extract customer name | PASS |
| Extract customer city | PASS |
| Remember order ID | PASS |
| Retrieve compensation context | PASS |
| Recall name in Turn 11 | PASS |
| Recall order ID in Turn 11 | PASS |
| Recall mobile-number question in Turn 12 | PASS |

**Overall result: 7/7 checks passed.**

Important observations:

- Turn 11 successfully recalled the customer's name, Aarav, and order ID, ORD000266.
- Turn 12 retrieved the earlier mobile-number question from Turn 6.
- The semantic similarity score for the Turn 6 retrieval was approximately 0.5552.

## 7. Limitations

- Key-fact extraction uses regular expressions and supports only simple patterns.
- The context budget uses whitespace-separated words as an approximation, not an actual tokenizer.
- Semantic retrieval depends on embedding similarity and may return imperfect matches.
- Memory is stored in application memory and is not persistent across application restarts.
- The current implementation does not provide production-grade customer identity verification or data-retention controls.

## 8. Conclusion

The hybrid memory system allows the prototype to preserve customer facts, maintain recent conversation context and retrieve relevant earlier messages using semantic similarity. The 12-turn evaluation demonstrates that important information can still be recalled after several intervening interactions.