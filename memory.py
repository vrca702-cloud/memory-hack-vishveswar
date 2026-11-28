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

# Every app the mock world exposes. Used to pick which tool schemas to load.
ALL_APPS = ["slack", "calendar", "email", "docs", "tasks", "reminders", "contacts"]

APP_KEYWORDS = {
    "slack": ["slack", "channel", "dm", "direct message", "thread", "send message", "@"],
    "calendar": ["calendar", "meeting", "event", "appointment", "dentist", "gym",
                 "free slot", "book", "schedule", "1:1", "1-on-1"],
    "email": ["email", "mail", "inbox", "reply", "send email", "thread"],
    "docs": ["doc", "document", "runbook", "comment"],
    "tasks": ["task", "ticket", "review", "pr", "key", "update task"],
    "reminders": ["remind", "reminder", "remember", "alert"],
    "contacts": ["contact", "lookup", "who is", "find"],
}


def llm(messages, max_tokens: int = 500, temperature: float = 0.2, tools=None) -> dict:
    """One chat completion through the allowed model. Returns the full choice message dict."""
    payload = {"model": MODEL, "messages": messages,
               "max_tokens": max_tokens, "temperature": temperature}
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
        method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["choices"][0]["message"]


def llm_text(messages, max_tokens: int = 500, temperature: float = 0.2) -> str:
    """Convenience wrapper returning just the content string."""
    msg = llm(messages, max_tokens=max_tokens, temperature=temperature)
    return msg.get("content") or ""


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
        if os.path.exists(self.db_path):
            try:
                os.remove(self.db_path)
            except PermissionError:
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
            res_str = llm_text(prompt, max_tokens=600, temperature=0.1)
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
            answer_text = llm_text(prompt, max_tokens=400, temperature=0.1).strip()
        except Exception:
            answer_text = "I don't know"

        if not answer_text or "i don't know" in answer_text.lower() or "don't know" in answer_text.lower():
            return {"answer": "I don't know", "evidence": [], "trace": trace}

        # Gather evidence message IDs used
        evidence = []
        seen_msg_ids = set()
        for f in retrieved_facts:
            if f["message_id"] not in seen_msg_ids:
                evidence.append({"message_id": f["message_id"], "text": f["raw_text"][:300]})
                seen_msg_ids.add(f["message_id"])

        return {"answer": answer_text, "evidence": evidence[:5], "trace": trace}

    # ------------------------------------------------------------------ /act ---

    def _detect_apps(self, request: str) -> list[str]:
        """Guess which mock-world apps a request touches, so we load only relevant schemas."""
        r = request.lower()
        hits = [app for app, keys in APP_KEYWORDS.items() if any(k in r for k in keys)]
        # Contact/messaging intent: always load slack (and email) so we can actually reach people.
        if any(k in r for k in ["tell", "message", "dm", "send", "remind", "ping", "notify", "contact"]) or "@" in r:
            for app in ("slack", "email", "contacts"):
                if app not in hits:
                    hits.append(app)
        return hits or ALL_APPS

    def _fetch_tools(self, tools_url: str, apps: list[str]) -> list[dict]:
        qs = "?apps=" + ",".join(apps) if apps else ""
        req = urllib.request.Request(f"{tools_url}{qs}",
                                     headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read())
        return data.get("tools", [])

    def _call_tool(self, tools_url: str, name: str, arguments: dict) -> dict:
        req = urllib.request.Request(
            f"{tools_url}/{name}",
            data=json.dumps(arguments).encode(),
            headers={"Content-Type": "application/json"},
            method="POST")
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read()
            return json.loads(raw) if raw else {}

    def act(self, request: str, world: dict) -> dict:
        """Carry out `request` using the mock world's tools."""
        trace = []
        trace.append(f"Act request: {request}")
        tools_url = world.get("tools_url")
        if not tools_url:
            return {"reply": "Error: no tools_url provided", "trace": trace}

        # Gather relevant memory to inform the action (without blowing the token budget).
        memory_context = ""
        try:
            ans_res = self.answer(request)
            if ans_res.get("answer") and ans_res["answer"] != "I don't know":
                memory_context = f"Relevant memory: {ans_res['answer']}"
        except Exception:
            pass

        # Fetch tool schemas for the relevant apps only (schemas count toward the 8K cap).
        try:
            apps = self._detect_apps(request)
            tools = self._fetch_tools(tools_url, apps)
            trace.append(f"Fetched {len(tools)} tools for apps={apps}")
        except Exception as e:
            return {"reply": f"Failed to list tools: {e}", "trace": trace}

        if not tools:
            return {"reply": "No tools available for this request.", "trace": trace}

        # World already returns OpenAI function-calling schemas; normalize them.
        oai_tools = []
        for t in tools:
            fn = t.get("function", t)
            oai_tools.append({
                "type": "function",
                "function": {
                    "name": fn.get("name"),
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                },
            })

        messages = [
            {"role": "system", "content": (
                "You are an assistant that carries out user requests using the available tools. "
                + memory_context + "\n"
                "RULES:\n"
                "1. Be DECISIVE. Once you have identified the right person, time, or tool, CALL it. Do not keep searching forever.\n"
                "2. If a standing preference blocks sending now (e.g. user said never message X after 9 pm), do NOT send. Instead schedule it for the next acceptable time (slack_schedule_message) or set a reminder, and TELL the user why you waited.\n"
                "3. If memory says a plan is cancelled, do NOT message the attendees. Tell the user it is cancelled.\n"
                "4. For calendar blocking, create events at the NEW time the user specified (e.g. gym at 7 pm), not any old time, and skip days that clash.\n"
                "5. Never act on cancelled plans or forgotten information, and respect standing preferences.\n"
            )},
            {"role": "user", "content": f"Request: {request}"},
        ]

        tool_results = []
        for _ in range(10):  # safety cap on tool-calling rounds
            try:
                msg = llm(messages, max_tokens=600, temperature=0.2, tools=oai_tools)
            except Exception as e:
                trace.append(f"LLM call failed: {e}")
                break

            content = msg.get("content") or ""
            tool_calls = msg.get("tool_calls") or []

            if tool_calls:
                messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    name = fn.get("name")
                    args_raw = fn.get("arguments", "{}")
                    try:
                        args = json.loads(args_raw) if isinstance(args_raw, str) else (args_raw or {})
                    except Exception:
                        args = {}
                    trace.append(f"Calling tool {name} with {args}")
                    try:
                        result = self._call_tool(tools_url, name, args)
                        tool_results.append({"tool": name, "result": result})
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc.get("id", "call_1"),
                            "content": json.dumps(result)[:4000],
                        })
                    except Exception as e:
                        trace.append(f"Tool {name} error: {e}")
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc.get("id", "call_1"),
                            "content": json.dumps({"error": str(e)})[:4000],
                        })
                continue  # let the model incorporate tool results

            # No tool calls: produce the final text reply.
            reply = content.strip() or "I'm not sure how to help with that."
            trace.append(f"Final reply: {reply[:200]}")
            return {"reply": reply, "trace": trace}

        # Exhausted tool-calling rounds without a final answer.
        if tool_results:
            reply = f"I completed {len(tool_results)} tool call(s) but did not reach a final answer."
        else:
            reply = "I wasn't able to complete that request."
        return {"reply": reply, "trace": trace}
