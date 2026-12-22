
import re
import json
from pathlib import Path

POLICY_PATH = Path("data/raw/policies.md")
OUTPUT_DIR = Path("data/processed")


def section_chunking(text):
    """Keep each policy section together with its policy ID."""

    sections = re.split(r"(?=^## P\d{2}\s*-)", text, flags=re.MULTILINE)

    chunks = []

    for section in sections:
        section = section.strip()

        if not section.startswith("## P"):
            continue

        match = re.match(r"## (P\d{2})\s*-\s*(.*)", section)

        if match:
            policy_id = match.group(1)

            chunks.append({
                "chunk_id": f"{policy_id}_section",
                "policy_id": policy_id,
                "text": section
            })

    return chunks


def fixed_chunking(text, chunk_size=200):
    """Split the entire document into fixed character chunks."""

    chunks = []

    for start in range(0, len(text), chunk_size):
        end = min(start + chunk_size, len(text))

        chunks.append({
            "chunk_id": f"fixed_{len(chunks) + 1:03d}",
            "start": start,
            "end": end,
            "text": text[start:end]
        })

    return chunks


def inspect_boundaries(text, chunks):
    """Find fixed chunks that split words or sentences."""

    boundaries = []

    for i in range(len(chunks) - 1):
        boundary = chunks[i]["end"]

        if boundary >= len(text):
            continue

        previous_char = text[boundary - 1]
        next_char = text[boundary]

        splits_word = (
            previous_char.isalnum()
            and next_char.isalnum()
        )

        ends_mid_sentence = (
            previous_char not in ".!?\n"
        )

        if splits_word or ends_mid_sentence:
            boundaries.append({
                "chunk": chunks[i]["chunk_id"],
                "left": chunks[i]["text"][-45:],
                "right": chunks[i + 1]["text"][:45],
                "splits_word": splits_word,
                "ends_mid_sentence": ends_mid_sentence
            })

    return boundaries


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    text = POLICY_PATH.read_text(encoding="utf-8")

    section_chunks = section_chunking(text)
    fixed_chunks = fixed_chunking(text, 200)

    with open(
        OUTPUT_DIR / "policy_chunks_section.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(section_chunks, file, indent=4, ensure_ascii=False)

    with open(
        OUTPUT_DIR / "policy_chunks_fixed.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(fixed_chunks, file, indent=4, ensure_ascii=False)

    print("\n========== POLICY CHUNKING RESULTS ==========")

    print("Original document characters:", len(text))
    print("Section-based chunks:", len(section_chunks))
    print("Fixed 200-character chunks:", len(fixed_chunks))

    print("\nPolicy IDs detected:")

    for chunk in section_chunks:
        print(chunk["policy_id"], "-", chunk["text"].splitlines()[0])

    boundaries = inspect_boundaries(text, fixed_chunks)

    print("\n========== FIXED CHUNK BOUNDARY INSPECTION ==========")
    print("Problematic boundaries found:", len(boundaries))

    for boundary in boundaries[:3]:
        print("\nChunk:", boundary["chunk"])
        print("Left:", repr(boundary["left"]))
        print("Right:", repr(boundary["right"]))
        print("Splits word:", boundary["splits_word"])
        print("Ends mid-sentence:", boundary["ends_mid_sentence"])

    print("\nSaved:")
    print("data/processed/policy_chunks_section.json")
    print("data/processed/policy_chunks_fixed.json")


if __name__ == "__main__":
    main()
