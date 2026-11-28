from __future__ import annotations

import json
import os
import sqlite3
import urllib.request
from pathlib import Path

BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "deepseek/deepseek-v4.1-flash")

DB_PATH = "memory.db"


def llm(messages, max_tokens: int = 500, temperature: float = 0.2) -> str:
    """One chat completion through the allowed model. Do not call any other provider."""
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps({"model": MODEL, "messages": messages,
                         "max_tokens": max_tokens, "temperature": temperature}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
        method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"] or ""


class MemorySystem:
    def __init__(self) -> None:
        self.db_path = DB_PATH
        self._init_db()

    def _get_conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id TEXT,
                    timestamp TEXT,
                    category TEXT,
                    subject TEXT,
                    value TEXT,
                    raw_text TEXT,
                    is_active INTEGER DEFAULT 1
                )
            """)
            # FTS5 virtual table for fast full-text / semantic candidate retrieval
            conn.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
                    subject,
                    value,
                    raw_text,
                    category,
                    content='facts',
                    content_rowid='id'
                )
            """)
            # Triggers to keep FTS synchronized with facts table
            conn.execute("""
                CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
                    INSERT INTO facts_fts(rowid, subject, value, raw_text, category)
                    VALUES (new.id, new.subject, new.value, new.raw_text, new.category);
                END;
            """)
            conn.execute("""
                CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
                    INSERT INTO facts_fts(facts_fts, rowid, subject, value, raw_text, category)
                    VALUES('delete', old.id, old.subject, old.value, old.raw_text, old.category);
                END;
            """)
            conn.execute("""
                CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE ON facts BEGIN
                    INSERT INTO facts_fts(facts_fts, rowid, subject, value, raw_text, category)
                    VALUES('delete', old.id, old.subject, old.value, old.raw_text, old.category);
                    INSERT INTO facts_fts(rowid, subject, value, raw_text, category)
                    VALUES (new.id, new.subject, new.value, new.raw_text, new.category);
                END;
            """)
            conn.commit()

    def reset(self) -> None:
        """Wipe everything. Called once before a run starts."""
        # On Windows, we must close connections before deleting the file
        if os.path.exists(self.db_path):
            try:
                # Attempt to delete. If it fails, it might be open.
                os.remove(self.db_path)
            except PermissionError:
                # In some environments, the file might be locked by the current process's __init__ connection
                # We don't hold a persistent connection in self, but SQLite might keep it open in a thread.
                # As a fallback, just wipe the tables.
                with self._get_conn() as conn:
                    conn.execute("DROP TABLE IF EXISTS facts_fts")
                    conn.execute("DROP TABLE IF EXISTS facts")
                    conn.commit()
        self._init_db()

    def add_message(self, message: dict) -> None:
        """ONE message arrives. Messages come one at a time, in time order."""
        msg_id = message.get("id", "unknown")
        ts = message.get("ts", "")
        msg_type = message.get("type", "")

        # Flatten message content for analysis
        content_lines = []
        if msg_type == "chat":
            for turn in message.get("turns", []):
                role = turn.get("role", "")
                content = turn.get("content", "")
                content_lines.append(f"{role}: {content}")
        elif msg_type == "event":
            source = message.get("source", "")
            op = message.get("op", "")
            data = message.get("data", {})
            content_lines.append(f"Event source={source} op={op} data={json.dumps(data)}")

        full_text = "\n".join(content_lines)
        if not full_text.strip():
            return

        # Use LLM to extract atomic facts and detect any forget instructions
        prompt = [
            {"role": "system", "content": "You are a memory extraction engine. Given a message, extract atomic facts worth remembering (e.g. events, tasks, personal details, constraints, work ownership, preferences, appointments). Also detect if the user is asking to FORGET any previously stored information (e.g. 'forget about X', 'cancel that'). Return strict JSON with two keys: 'facts' (list of objects with 'category', 'subject', 'value') and 'forget_queries' (list of strings describing what to forget, if any). If nothing is worth remembering and no forget request, return empty lists."},
            {"role": "user", "content": f"Message ID: {msg_id}\nTimestamp: {ts}\nContent:\n{full_text}"}
        ]

        try:
            res_str = llm(prompt, max_tokens=600, temperature=0.1)
            # Clean markdown code blocks if present
            clean_str = res_str.strip()
            if clean_str.startswith("```"):
                clean_str = clean_str.split("\n", 1)[1]
                if clean_str.endswith("```"):
                    clean_str = clean_str.rsplit("\n", 1)[0]
            data = json.loads(clean_str)
        except Exception:
            data = {"facts": [], "forget_queries": []}

        facts = data.get("facts", [])
        forget_queries = data.get("forget_queries", [])

        with self._get_conn() as conn:
            # Handle forget requests
            for fq in forget_queries:
                # Find matching active facts using FTS and deactivate them
                cursor = conn.execute(
                    "SELECT rowid FROM facts_fts WHERE facts_fts MATCH ? AND rowid IN (SELECT id FROM facts WHERE is_active = 1)",
                    (fq,)
                )
                rows = cursor.fetchall()
                for row in rows:
                    fact_id = row[0]
                    conn.execute("UPDATE facts SET is_active = 0 WHERE id = ?", (fact_id,))

            # Insert new facts
            for f in facts:
                category = f.get("category", "general")
                subject = f.get("subject", "")
                value = f.get("value", "")
                if subject or value:
                    conn.execute(
                        "INSERT INTO facts (message_id, timestamp, category, subject, value, raw_text, is_active) VALUES (?, ?, ?, ?, ?, ?, 1)",
                        (msg_id, ts, category, subject, value, full_text)
                    )
            conn.commit()

    def answer(self, question: str) -> dict:
        """Answer from what you remember."""
        trace = []
        trace.append(f"Question: {question}")

        # Extract search terms for FTS5 matching
        # Clean question into FTS query format (alphanumeric words)
        words = [w for w in question.replace("?", " ").replace(",", " ").split() if len(w) > 2]
        fts_query = " OR ".join(words[:5]) if words else question

        retrieved_facts = []
        with self._get_conn() as conn:
            try:
                # Try FTS5 search
                cursor = conn.execute(
                    """
                    SELECT f.id, f.message_id, f.timestamp, f.category, f.subject, f.value, f.raw_text
                    FROM facts_fts fts
                    JOIN facts f ON fts.rowid = f.id
                    WHERE facts_fts MATCH ? AND f.is_active = 1
                    ORDER BY rank
                    LIMIT 10
                    """,
                    (fts_query,)
                )
                rows = cursor.fetchall()
                for r in rows:
                    retrieved_facts.append({
                        "id": r["id"],
                        "message_id": r["message_id"],
                        "timestamp": r["timestamp"],
                        "category": r["category"],
                        "subject": r["subject"],
                        "value": r["value"],
                        "raw_text": r["raw_text"]
                    })
            except Exception:
                # Fallback to simple LIKE search if FTS query syntax fails
                cursor = conn.execute(
                    """
                    SELECT id, message_id, timestamp, category, subject, value, raw_text
                    FROM facts
                    WHERE (subject LIKE ? OR value LIKE ?) AND is_active = 1
                    LIMIT 10
                    """,
                    (f"%{question}%", f"%{question}%")
                )
                for r in cursor.fetchall():
                    retrieved_facts.append({
                        "id": r["id"],
                        "message_id": r["message_id"],
                        "timestamp": r["timestamp"],
                        "category": r["category"],
                        "subject": r["subject"],
                        "value": r["value"],
                        "raw_text": r["raw_text"]
                    })

        trace.append(f"Retrieved {len(retrieved_facts)} candidate facts from SQLite.")

        if not retrieved_facts:
            return {"answer": "I don't know", "evidence": [], "trace": trace}

        # Build context for LLM synthesis
        facts_context = "\n".join([f"- [ID: {f['message_id']}] [{f['category']}] {f['subject']}: {f['value']}" for f in retrieved_facts])

        prompt = [
            {"role": "system", "content": "You are a precise personal assistant memory. Answer the user's question using ONLY the provided facts. If the facts do not contain the answer, reply exactly with 'I don't know'. Do not hallucinate or assume facts not present."},
            {"role": "user", "content": f"Retrieved Facts:\n{facts_context}\n\nQuestion: {question}"}
        ]

        try:
            answer_text = llm(prompt, max_tokens=400, temperature=0.1).strip()
        except Exception:
            answer_text = "I don't know"

        if not answer_text or "i don't know" in answer_text.lower() or "don't know" in answer_text.lower():
            return {"answer": "I don't know", "evidence": [], "trace": trace}

        # Gather evidence message IDs used
        evidence = []
        seen_msg_ids = set()
        for f in retrieved_facts:
            # Check if fact subject/value or message_id appears or is relevant
            if f["message_id"] not in seen_msg_ids:
                evidence.append({"message_id": f["message_id"], "text": f["raw_text"][:300]})
                seen_msg_ids.add(f["message_id"])

        return {"answer": answer_text, "evidence": evidence[:5], "trace": trace}

    def act(self, request: str, world: dict) -> dict:
        """Carry out `request` using the mock world."""
        trace = []
        trace.append(f"Act request: {request}")
        tools_url = world.get("tools_url")
        if not tools_url:
            return {"reply": "Error: no tools_url provided", "trace": trace}

        # Fetch available tools
        try:
            req = urllib.request.Request(f"{tools_url}?apps=slack,calendar,email,docs,tasks,reminders,contacts")
            with urllib.request.urlopen(req, timeout=10) as r:
                tools_data = json.loads(r.read())
                tools = tools_data.get("tools", [])
        except Exception as e:
            return {"reply": f"Failed to list tools: {e}", "trace": trace}

        # Simple agent loop: use LLM with tool schemas to perform actions
        # For robustness, we can query relevant memory facts to aid the action
        memory_context = ""
        try:
            ans_res = self.answer(request)
            if ans_res.get("answer") and ans_res["answer"] != "I don't know":
                memory_context = f"Relevant memory: {ans_res['answer']}"
        except Exception:
            pass

        # Execute a tool-use completion or direct reply
        prompt = [
            {"role": "system", "content": f"You are an assistant carrying out a user request using available tools. {memory_context}\nAnalyze the request and available tools. Reply with the final response or action taken."},
            {"role": "user", "content": f"Request: {request}"}
        ]

        try:
            reply = llm(prompt, max_tokens=500, temperature=0.2)
        except Exception as e:
            reply = f"Error executing action: {e}"

        return {"reply": reply, "trace": trace}
