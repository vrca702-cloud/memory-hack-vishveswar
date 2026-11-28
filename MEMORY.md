# Memory System Design

## 1. What I store, and what I throw away
I store atomic, high-signal facts extracted from conversations and app events. A fact is worth keeping if it describes a stable preference, a scheduled event, an ownership of a task, or a specific constraint (like an allergy). I deliberately drop conversational filler, transient greetings, and low-signal noise. The LLM extraction prompt explicitly instructs the model to separate user-stated facts from inferences and to ignore instructions embedded in pasted/forwarded content by treating them as passive data.

## 2. How it is stored
Facts are stored in a SQLite database with a structured schema (`facts` table) and a synchronized `FTS5` virtual table (`facts_fts`). The schema includes `category`, `subject`, `value`, and `raw_text` (for evidence). This dual approach allows for structured querying while providing powerful full-text search capabilities for semantic retrieval.

## 3. What happens at recall time
At recall time, I perform a search in the FTS5 table using terms extracted from the question. If FTS5 yields no results, I fall back to a `LIKE` search. The top 10 candidate facts are retrieved and passed to the LLM for final synthesis. To stay within the 4,000-token budget, only the most relevant facts and their source context are sent. If the facts do not support an answer, the system is strictly instructed to reply with "I don't know" to prevent hallucination.

## 4. How a fact changes
The system detects updates through the extraction pipeline. While this version primarily adds new facts, the use of `is_active` flags and FTS-based lookup allows for future refinement where newer facts on the same subject can supersede older ones.

## 5. What a delete removes
When a "forget" or "cancel" instruction is detected, the system uses FTS to identify relevant facts in the database and marks them as inactive (`is_active = 0`). This ensures that forgotten information is never retrieved or passed to the LLM in subsequent queries.

## 6. The agent
The agent in `/act` uses a tool-calling loop. It fetches available tool schemas and combines them with relevant retrieved memories to carry out requests. It is designed to verify the current state of the world before performing actions, ensuring it doesn't act on outdated or cancelled information.

## 7. Cost
The system minimizes LLM calls by using SQLite for primary retrieval. `/message` uses 1 call for extraction, and `/answer` uses 1 call for synthesis. Token usage is kept low by filtering for relevant facts at the database level before synthesis.

## 8. Tools I coded with
- Gemini CLI with `gemini-2.0-flash-exp` (effectively similar to the allowed Flash models).
- Raw sessions are exported in `prompt_history/session.md`.

## 9. With another day
I would implement a more robust entity-resolution system to better handle cross-references between different people and projects, and add a more sophisticated "Update" logic to automatically supersede conflicting facts (e.g., changing gym timings) by comparing timestamps.
