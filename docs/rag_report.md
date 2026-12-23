# Part D — Retrieval-Augmented Generation (RAG) Report

## 1. Objective

The objective of Part D was to develop a Retrieval-Augmented Generation (RAG) system that answers customer questions using the Swiggy customer-support policy document.

The system retrieves relevant policy information and produces a policy-based response. It also includes refusal mechanisms for questions that are unrelated to the available policies or cannot be confidently matched.

## 2. Policy Knowledge Base

The knowledge base is based on `data/raw/policies.md`.

It contains 12 customer-support policies:

| Policy ID | Policy Category |
|---|---|
| P01 | Late delivery compensation |
| P02 | Refund timelines |
| P03 | Missing or wrong items |
| P04 | Food quality complaints |
| P05 | Failed payments |
| P06 | Cash on Delivery |
| P07 | Order cancellation |
| P08 | Promotional codes |
| P09 | Mobile number changes |
| P10 | Application problems |
| P11 | Gold membership |
| P12 | Complaint escalation |

Each policy provides information that can be retrieved when a customer asks a related question.

## 3. Document Chunking

Two chunking strategies were implemented in `src/policy_chunking.py`.

### Section-based chunking

The document is divided according to policy headings.

Each section retains:
- Policy ID.
- Chunk ID.
- Complete policy text.

The resulting section-based chunks are stored in:

`data/processed/policy_chunks_section.json`

### Fixed-size chunking

The second approach divides the document into fixed chunks of 200 characters.

The implementation also checks whether chunk boundaries split words or end in the middle of sentences.

The output is stored in:

`data/processed/policy_chunks_fixed.json`

Section-based chunking was selected for the retrieval pipeline because it preserves complete policy sections and their policy identifiers.

## 4. Embedding Generation

The `all-MiniLM-L6-v2` sentence-transformer model was used to convert policy text into numerical embeddings.

Each policy embedding has 384 dimensions.

The embeddings are stored in:

`data/processed/policy_embeddings.npz`

The retrieval system uses these embeddings to measure semantic similarity between a customer query and policy documents.

## 5. Hybrid Retrieval Architecture

The retrieval pipeline combines semantic similarity and keyword similarity.

### Semantic retrieval

The MiniLM model converts the customer query into a 384-dimensional embedding.

Cosine similarity is calculated between the query embedding and each stored policy embedding.

### Keyword retrieval

A TF-IDF vectorizer is used to represent policy documents and customer queries.

Configuration:
- English stopword removal.
- Unigram and bigram features.
- Sublinear term frequency.

Cosine similarity is then calculated between the query vector and policy vectors.

### Hybrid scoring

The two scores are combined using the following weighted formula:

\[
S_{combined}=0.60S_{semantic}+0.40S_{keyword}
\]

The semantic component receives 60% weight, while keyword matching receives 40%.

### Intent-aware reranking

Additional intent-based boosts are applied:

- Queries about wrong or missing items receive a 0.10 boost for P03.
- Queries about unresolved complaints receive a 0.10 boost for P12.

The final ranking score is:

\[
S_{final}=S_{combined}+S_{intent}
\]

The system sorts policies using this final score and returns the top three results.

## 6. RAG Answer Generation

The RAG pipeline is implemented in `src/rag.py`.

The workflow is:

1. Receive a customer query.
2. Validate that the query is not empty.
3. Load the policy store.
4. Retrieve the top three relevant policies.
5. Check the minimum retrieval score.
6. Check the score difference between the top two results.
7. Select the highest-ranked policy as the answer context.
8. Generate a policy-specific response.
9. Return the answer, policy ID, retrieved results and status.

### Answer generation approach

The current prototype uses a deterministic, policy-specific answer generator named `mock_llm`.

It selects a predefined response template based on the highest-ranked policy ID.

This approach provides predictable and reproducible answers for the prototype without requiring an external language-model API.

The system prompt is loaded from `prompts/system_prompt.md`, but the current template-based generator does not dynamically use the prompt to generate its response.

Therefore, the current implementation is a retrieval-based policy question-answering prototype with deterministic answer generation, rather than a fully generative LLM integration.

## 7. Refusal and Confidence Handling

The RAG system includes three checks before producing an answer.

### Minimum score threshold

The minimum retrieval score is:

`MIN_SCORE = 0.30`

If the highest-ranked policy score is below this threshold, the system returns:

`No policy found for this question.`

### Ambiguity check

The minimum score gap is:

`MIN_SCORE_GAP = 0.02`

If the difference between the top two policy scores is smaller than this threshold, the system treats the result as ambiguous and refuses to provide a policy answer.

### No-result handling

If no policy is retrieved, the system also returns the refusal response.

These mechanisms reduce the likelihood of returning an answer when the policy match is weak or ambiguous.

The retrieval score is a ranking signal, not a calibrated probability of answer correctness.

## 8. Retrieval Evaluation

The retrieval evaluation was performed using 12 test questions, one for each policy category.

The expected policy was compared with the retrieved top results.

### Results

| Metric | Correct | Total | Result |
|---|---:|---:|---:|
| Hit@1 | 12 | 12 | 100% |
| Hit@3 | 12 | 12 | 100% |

All 12 test queries retrieved the expected policy in the first position.

The expected policy was also present in the top three results for every query.

## 9. RAG Evaluation

The complete RAG pipeline was tested using:

- 12 in-scope customer questions.
- 3 out-of-scope questions.

### In-scope questions

The test set covered all 12 policy categories.

Results:

| Metric | Result |
|---|---:|
| Correct policy answers | 12/12 |
| Total questions | 12 |
| Policy accuracy | 100% |

Every in-scope question returned the expected policy ID and corresponding policy-specific answer.

### Out-of-scope questions

The system was tested with:

1. What is the capital of Australia?
2. Can you recommend a laptop under 60000 rupees?
3. Explain mutual funds and investment options.

All three questions received the expected refusal:

`No policy found for this question.`

| Metric | Result |
|---|---:|
| Correct refusals | 3 |
| Total out-of-scope questions | 3 |
| Refusal rate | 100% |

## 10. Evaluation Summary

| Evaluation | Result |
|---|---:|
| Retrieval Hit@1 | 100% |
| Retrieval Hit@3 | 100% |
| In-scope policy accuracy | 100% |
| Out-of-scope refusal rate | 100% |

These results demonstrate successful retrieval and policy-response behaviour on the selected test questions.

The evaluation dataset is small and manually defined, so these results should not be interpreted as guaranteed real-world performance.

## 11. Limitations

- The knowledge base contains only 12 predefined policies.
- The evaluation uses a limited set of manually written questions.
- The answer generator uses deterministic templates rather than a live generative LLM.
- Intent boosts currently cover selected policy categories rather than every possible intent.
- Retrieval similarity scores are not calibrated confidence probabilities.
- More varied customer wording, spelling errors and multi-intent questions require additional testing.
- Policy updates require refreshing the stored chunks, embeddings and policy index.
- Real-world deployment would require broader validation and monitoring.

## 12. Future Improvements

Potential improvements include:

- Integrating a language model to generate responses from retrieved policy context.
- Expanding the test dataset with paraphrased and multi-intent customer queries.
- Adding more detailed policy-level intent detection.
- Evaluating retrieval using a larger benchmark.
- Monitoring retrieval failures and ambiguous questions.
- Adding policy versioning and automated index updates.

## 13. Conclusion

Part D successfully implemented a policy-based RAG prototype using section-based document chunking, MiniLM sentence embeddings, TF-IDF keyword retrieval and intent-aware reranking.

The system achieved 100% Hit@1 and Hit@3 on the 12-query retrieval evaluation. The complete RAG evaluation achieved 100% in-scope policy accuracy and 100% out-of-scope refusal rate on the selected test cases.

The deterministic answer generator provides reproducible policy-based responses and demonstrates the retrieval and refusal workflow. Integration with a generative language model remains a future improvement.