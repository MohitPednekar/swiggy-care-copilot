
import re
import numpy as np

from src.policy_retrieval import get_model


MAX_CONTEXT_TOKENS = 150
MIN_MEMORY_SCORE = 0.15


class Memory:
    """Conversation buffer, key facts and semantic vector memory."""

    def __init__(self):
        self.buffer = []
        self.key_facts = {}
        self.vector_memories = []
        self.turn_count = 0
        self.embedding_model = None

    def _get_embedding_model(self):
        """Load the embedding model only when required."""
        if self.embedding_model is None:
            self.embedding_model = get_model()

        return self.embedding_model

    def _extract_key_facts(self, text):
        """Extract simple personal and order-related facts."""

        name_match = re.search(
            r"\b(?:my name is|i am|i'm)\s+([A-Z][a-z]+)\b",
            text,
            re.IGNORECASE
        )

        if name_match:
            self.key_facts["name"] = name_match.group(1)

        city_match = re.search(
            r"\bfrom\s+([A-Z][a-zA-Z -]+?)(?:[.,!?]|$)",
            text
        )

        if city_match:
            self.key_facts["city"] = city_match.group(1).strip()

        order_match = re.search(
            r"\bORD\d{6}\b",
            text.upper()
        )

        if order_match:
            self.key_facts["last_order_id"] = order_match.group(0)

    def add_turn(self, role, text):
        """Add a user or assistant message to conversation memory."""

        if role not in ("user", "assistant"):
            raise ValueError(
                "Role must be 'user' or 'assistant'."
            )

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "Message text must be non-empty."
            )

        text = text.strip()

        if role == "user":
            self.turn_count += 1
            turn_number = self.turn_count

            # Extract important facts from customer messages.
            self._extract_key_facts(text)

            # Generate and store the semantic embedding.
            model = self._get_embedding_model()

            embedding = model.encode(
                [text],
                normalize_embeddings=True
            )[0]

            self.vector_memories.append({
                "turn": turn_number,
                "text": text,
                "embedding": np.asarray(
                    embedding,
                    dtype=np.float32
                )
            })

        else:
            # Assistant response belongs to the latest user turn.
            turn_number = self.turn_count

        turn = {
            "turn": turn_number,
            "role": role,
            "text": text
        }

        self.buffer.append(turn)

        return turn

    def get(self, key, default=None):
        """Retrieve a saved key fact."""
        return self.key_facts.get(key, default)

    def recall(self, query, k=2):
        """Retrieve earlier user messages using cosine similarity."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Recall query must be non-empty text."
            )

        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError(
                "k must be a positive integer."
            )

        if not self.vector_memories:
            return []

        model = self._get_embedding_model()

        query_embedding = model.encode(
            [query],
            normalize_embeddings=True
        )[0]

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        scored = []

        for memory in self.vector_memories:

            # Do not retrieve the current message as an old memory.
            if memory["turn"] == self.turn_count:
                continue

            score = float(
                np.dot(
                    query_embedding,
                    memory["embedding"]
                )
            )

            # Ignore weak or unrelated matches.
            if score >= MIN_MEMORY_SCORE:
                scored.append({
                    "turn": memory["turn"],
                    "text": memory["text"],
                    "score": score
                })

        scored.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return scored[:k]

    def history_for_prompt(self):
        """Return recent conversation history within the token budget."""

        selected = []
        token_count = 0

        for turn in reversed(self.buffer):
            formatted = (
                f"{turn['role']}: {turn['text']}"
            )

            turn_tokens = len(formatted.split())

            if token_count + turn_tokens > MAX_CONTEXT_TOKENS:
                continue

            selected.append(formatted)
            token_count += turn_tokens

        selected.reverse()

        return "\n".join(selected)

    def build_context(self, query):
        """Build key facts, recent history and recalled memories."""

        recalled = self.recall(query, k=2)

        facts = "\n".join(
            f"{key}: {value}"
            for key, value in self.key_facts.items()
        )

        if not facts:
            facts = "No key facts saved."

        recalled_text = "\n".join(
            (
                f"Turn {item['turn']}: {item['text']} "
                f"(similarity: {item['score']:.4f})"
            )
            for item in recalled
        )

        if not recalled_text:
            recalled_text = "No relevant earlier turns found."

        return {
            "key_facts": facts,
            "recent_history": self.history_for_prompt(),
            "recalled_turns": recalled,
            "recalled_text": recalled_text
        }


if __name__ == "__main__":

    memory = Memory()

    memory.add_turn(
        "user",
        "Hi, I am Aarav from Pune."
    )

    memory.add_turn(
        "assistant",
        "Hello Aarav!"
    )

    memory.add_turn(
        "user",
        "My order ORD000266 was very late."
    )

    memory.add_turn(
        "assistant",
        "I can help check the compensation."
    )

    print("\n========== KEY FACTS ==========")
    print("Name:", memory.get("name"))
    print("City:", memory.get("city"))
    print("Last order:", memory.get("last_order_id"))

    print("\n========== RECENT HISTORY ==========")
    print(memory.history_for_prompt())

    print("\n========== VECTOR RECALL ==========")
    print(
        memory.recall(
            "Which order did I complain about?",
            k=2
        )
    )

    print("\n========== COMPLETE MEMORY CONTEXT ==========")
    print(
        memory.build_context(
            "Which order did I complain about?"
        )
    )
