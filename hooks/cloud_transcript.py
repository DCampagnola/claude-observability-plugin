#!/usr/bin/env python3
"""Build a transcript from hook payloads when Claude Code provides none.

Claude Code cloud sessions run hooks with an empty transcript_path, and there
is no transcript file on the machine that runs the hook. The payloads of the
other hook events hold the conversation though, so this module:

1. appends each payload to an event file (`main`, one short process per event);
2. turns the recorded events into transcript rows at Stop and SessionEnd
   (`build_transcript`, called by langfuse_hook.py), which the normal
   transcript pipeline then reads.

Must stay stdlib-only: `main` runs once per event under plain python3.
"""

import contextlib
import json
import os
import re
import subprocess
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

CLOUD_DIR_NAME = "cloud_sessions"
MISSING_PROMPT_TEXT = "[prompt not recorded]"
AGENT_TOOLS = ("Agent", "Task")
# Payload fields copied as they are into the "hook" object of the metadata.
TURN_FIELDS = (
    "prompt_id", "session_title", "attachments", "model", "context_window",
    "stop_hook_active", "background_tasks", "session_crons", "reason",
)
# Tool inputs that show which repository a call worked in.
PATH_INPUTS = ("file_path", "notebook_path", "path", "command")
TOOL_FIELDS = ("duration_ms", "is_interrupt", "mcp_server", "agent_id", "agent_type")
MAIN = ""  # Stream key of the main conversation; subagents use their agent_id.

_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")


def is_safe_id(value: Any) -> bool:
    """Ids become file names, so anything that could leave the directory is refused."""
    return isinstance(value, str) and _SAFE_ID.fullmatch(value) is not None


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ----------------- Files -----------------
@contextlib.contextmanager
def _locked(session_dir: Path) -> Iterator[None]:
    session_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    with open(session_dir / "lock", "a+", encoding="utf-8") as fh:
        try:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        except ImportError:
            pass
        yield


def _append_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(row) + "\n" for row in rows))


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def record_event(state_dir: Path, payload: Dict[str, Any], at: Optional[str] = None) -> bool:
    """Append one payload to the session's event file.

    Does nothing when the payload names a transcript: the file is the better
    source, and recording too would store the conversation twice.
    """
    session_id = payload.get("session_id")
    if payload.get("transcript_path") or not is_safe_id(session_id):
        return False
    session_dir = state_dir / CLOUD_DIR_NAME / session_id
    with _locked(session_dir):
        _append_jsonl(session_dir / "events.jsonl", [{"at": at or now_iso(), "payload": payload}])
    return True


# ----------------- Git -----------------
def _git(cwd: str, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", cwd, *args], capture_output=True, text=True, timeout=2, check=False
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def find_session_repos(session_dir: str) -> List[str]:
    """The repo the session started in, or the clones directly inside its folder.

    Cloud sessions with several repositories start in the folder that holds them.
    """
    root = _git(session_dir, "rev-parse", "--show-toplevel")
    if root:
        return [root]
    try:
        return sorted(str(entry) for entry in Path(session_dir).iterdir() if (entry / ".git").exists())
    except OSError:
        return []


def _remote_name(repo: str) -> str:
    # Keep only owner/name: a remote URL can contain credentials.
    remote = re.search(
        r"([^/:@]+/[^/:@]+?)(?:\.git)?/?$", _git(repo, "config", "--get", "remote.origin.url")
    )
    return remote.group(1) if remote else ""


def _last_mentioned(text: str, repos: List[str]) -> Optional[str]:
    """The repo whose path comes last in a file path or shell command."""
    last = {
        repo: max((match.start() for match in re.finditer(re.escape(repo) + r"(?![\w.-])", text)), default=-1)
        for repo in repos
    }
    best = max(repos, key=lambda repo: last[repo], default=None)
    return best if best is not None and last[best] >= 0 else None


def get_git_fields(used: List[Tuple[str, str]], session_dir: str) -> Dict[str, Any]:
    """Repository and branch the turn used last, and all repos of the session.

    `used` holds ("dir", working directory) and ("text", tool input) in order of
    use. When none of them is in a repo, the session's only repo is taken. With
    several, any choice would be a guess.
    """
    repos = find_session_repos(session_dir) if session_dir else []
    root = None
    for kind, value in dict.fromkeys(reversed(used)):
        if kind == "text":
            root = _last_mentioned(value, repos)
        elif _git(value, "rev-parse", "--git-dir"):
            root = value
        if root:
            break
    if root is None and len(repos) == 1:
        root = repos[0]
    fields = {
        "repositories": list(dict.fromkeys(_remote_name(repo) or Path(repo).name for repo in repos)),
        "repository": _remote_name(root) if root else "",
        "gitBranch": _git(root, "branch", "--show-current") if root else "",
    }
    return {name: value for name, value in fields.items() if value}


# ----------------- Events to transcript rows -----------------
def _shift(timestamp: str, milliseconds: Any) -> str:
    if not isinstance(milliseconds, (int, float)) or milliseconds <= 0:
        return timestamp
    try:
        return (datetime.fromisoformat(timestamp) - timedelta(milliseconds=milliseconds)).isoformat()
    except (ValueError, OverflowError):
        return timestamp


def _pick(payload: Dict[str, Any], names: Tuple[str, ...]) -> Dict[str, Any]:
    return {name: payload[name] for name in names if payload.get(name) not in (None, "", [], {})}


def _as_content(value: Any) -> Any:
    return value if isinstance(value, (str, list)) else json.dumps(value, ensure_ascii=False)


class TranscriptBuilder:
    """Turns events into rows. `state` is JSON and carries over between runs."""

    def __init__(self, session_id: str, state: Dict[str, Any]):
        self.session_id = session_id
        self.state = state
        self.streams: Dict[str, Dict[str, Any]] = state.setdefault("streams", {})
        # Finished tool calls by tool_use_id, until their batch is reported.
        self.tools: Dict[str, Dict[str, Any]] = state.setdefault("tools", {})
        # Launch details by agent_id.
        self.agents: Dict[str, Dict[str, Any]] = state.setdefault("agents", {})
        self.rows: Dict[str, List[Dict[str, Any]]] = {}
        # Main-conversation turns started in this run: user row and places used.
        self.turns: List[Dict[str, Any]] = []

    def stream(self, key: str) -> Dict[str, Any]:
        return self.streams.setdefault(
            key, {"started": False, "texts": [], "text_at": None, "last_text": "", "model": None}
        )

    def _add_row(self, key: str, row_type: str, at: str, message: Dict[str, Any], **extra: Any) -> None:
        self.rows.setdefault(key, []).append({
            "type": row_type,
            "uuid": str(uuid.uuid4()),
            "timestamp": at,
            "sessionId": self.session_id,
            "message": {"role": row_type, **message},
            **extra,
        })

    def _start(self, key: str, at: str, prompt: Any, cwd: Any) -> None:
        extra = {"cwd": cwd} if isinstance(cwd, str) and cwd else {}
        self._add_row(key, "user", at, {"content": prompt}, **extra)
        self.stream(key).update(started=True, last_text="")
        if key == MAIN:
            self.turns.append({"row": self.rows[key][-1], "used": [], "cwd": None})

    def _ensure_started(self, key: str, at: str, cwd: Any) -> None:
        # Rows before the first user row are ignored downstream, so a session
        # whose prompt was not seen (plugin enabled mid-turn) needs a stand-in.
        if not self.stream(key)["started"]:
            prompt = self.agents.get(key, {}).get("prompt") or MISSING_PROMPT_TEXT
            self._start(key, at, prompt, cwd)

    def _add_response(self, key: str, at: str, calls: List[Dict[str, Any]], cwd: Any) -> None:
        """Write one model response: the text shown so far plus its tool calls."""
        stream = self.stream(key)
        text = "\n\n".join(part["text"] for part in stream["texts"] if part["text"])
        text_at = stream["text_at"] or at
        stream.update(texts=[], text_at=None)
        if not text and not calls:
            return
        self._ensure_started(key, text_at, cwd)

        blocks = []
        if text:
            blocks.append((text_at, {"type": "text", "text": text}))
            stream["last_text"] = text
        results = []
        for call in calls:
            tool_use_id = call.get("tool_use_id")
            done = self.tools.pop(tool_use_id, {})
            done_at = done.get("at") or at
            blocks.append((_shift(done_at, done.get("duration_ms")), {
                "type": "tool_use",
                "id": tool_use_id,
                "name": call.get("tool_name"),
                "input": call.get("tool_input"),
            }))
            results.append((done_at, call, done))

        # Rows that share a message id are merged into one response. A row per
        # block keeps the start time of each tool call.
        message_id = f"hook_{uuid.uuid4().hex}"
        for block_at, block in sorted(blocks, key=lambda item: item[0]):
            message: Dict[str, Any] = {"id": message_id, "content": [block]}
            if stream["model"]:
                message["model"] = stream["model"]
            self._add_row(key, "assistant", block_at, message)
        for done_at, call, done in results:
            result = {
                "type": "tool_result",
                "tool_use_id": call.get("tool_use_id"),
                "content": _as_content(call.get("tool_response")),
            }
            if done.get("is_error"):
                result["is_error"] = True
            # Always set the marker: without it, any result that quotes the
            # launch text of an async agent would hold the turn back.
            extra: Dict[str, Any] = {"toolUseResult": {"isAsync": bool(done.get("is_async"))}}
            if done.get("fields"):
                extra["hookFields"] = done["fields"]
            self._add_row(key, "user", done_at, {"content": [result]}, **extra)

    def _flush(self, key: str, at: str, cwd: Any) -> None:
        """Close a response that ended without a PostToolBatch event."""
        leftovers = [
            {"tool_use_id": tool_use_id, **tool["call"]}
            for tool_use_id, tool in self.tools.items()
            if tool["stream"] == key
        ]
        self._add_response(key, at, leftovers, cwd)

    def _finish(self, key: str, at: str, payload: Dict[str, Any]) -> None:
        cwd = payload.get("cwd")
        self._flush(key, at, cwd)
        # MessageDisplay normally delivered this text already.
        last = payload.get("last_assistant_message")
        stream = self.stream(key)
        if isinstance(last, str) and last.strip() and last.strip() not in stream["last_text"]:
            stream.update(texts=[{"id": None, "text": last}], text_at=at)
            self._add_response(key, at, [], cwd)

    def _on_tool_done(self, key: str, at: str, payload: Dict[str, Any], failed: bool) -> None:
        tool_use_id = payload.get("tool_use_id")
        if not isinstance(tool_use_id, str) or not tool_use_id:
            return
        response = payload.get("error") if failed else payload.get("tool_response")
        tool_input = payload.get("tool_input")
        tool: Dict[str, Any] = {
            "stream": key,
            "at": at,
            "duration_ms": payload.get("duration_ms"),
            "is_error": failed,
            "fields": _pick(payload, TOOL_FIELDS),
            "call": {
                "tool_name": payload.get("tool_name"),
                "tool_input": tool_input,
                "tool_response": response,
            },
        }
        self.tools[tool_use_id] = tool
        if payload.get("tool_name") not in AGENT_TOOLS or not isinstance(response, dict):
            return
        agent_id = response.get("agentId")
        if not is_safe_id(agent_id):
            return
        # Hold the turn for a background agent only when its SubagentStop can
        # be matched to this call. Otherwise nothing would release the turn.
        tool["is_async"] = response.get("status") == "async_launched" or response.get("isAsync") is True
        self.agents[agent_id] = {
            "tool_use_id": tool_use_id,
            "launched_by": key,
            "is_async": tool["is_async"],
            **self._launch_input(tool_input),
        }

    @staticmethod
    def _launch_input(tool_input: Any) -> Dict[str, Any]:
        tool_input = tool_input if isinstance(tool_input, dict) else {}
        return {
            "prompt": tool_input.get("prompt"),
            "description": tool_input.get("description"),
            "agent_type": tool_input.get("subagent_type"),
        }

    def _on_agent_stop(self, agent_id: str, at: str, payload: Dict[str, Any]) -> None:
        self._finish(agent_id, at, payload)
        self.stream(agent_id)["stopped"] = {
            "at": at, "result": payload.get("last_assistant_message") or ""
        }

    def _notify_finished_agents(self) -> None:
        """Report each finished background agent to the turn that launched it.

        Runs after all events, because an agent can stop before the event for
        its launch is recorded.
        """
        for agent_id, agent in self.agents.items():
            stopped = self.streams.get(agent_id, {}).get("stopped")
            if not agent["is_async"] or agent.get("notified") or not stopped:
                continue
            agent["notified"] = True
            self._add_row(agent["launched_by"], "user", stopped["at"], {"content": (
                f"<task-notification><task-id>{agent_id}</task-id>"
                f"<tool-use-id>{agent['tool_use_id']}</tool-use-id>"
                f"<result>{stopped['result']}</result></task-notification>"
            )})

    def add(self, at: str, payload: Dict[str, Any]) -> None:
        event = payload.get("hook_event_name")
        agent_id = payload.get("agent_id")
        key = agent_id if is_safe_id(agent_id) else MAIN
        cwd = payload.get("cwd")
        stream = self.stream(key)
        model = payload.get("model")
        if isinstance(model, str) and model:
            # "claude-x[1m]" selects a context window; prices use the bare id.
            stream["model"] = model.split("[", 1)[0]

        if event == "UserPromptSubmit":
            self._flush(key, at, cwd)
            self._start(key, at, payload.get("prompt") or "", cwd)
        elif event == "MessageDisplay":
            delta, message_id = payload.get("delta"), payload.get("message_id")
            if isinstance(delta, str):
                texts = stream["texts"]
                if texts and texts[-1]["id"] == message_id:
                    texts[-1]["text"] += delta
                else:
                    texts.append({"id": message_id, "text": delta})
                stream["text_at"] = at
        elif event in ("PostToolUse", "PostToolUseFailure"):
            self._on_tool_done(key, at, payload, failed=event == "PostToolUseFailure")
        elif event == "PostToolBatch":
            calls = payload.get("tool_calls")
            calls = [call for call in calls if isinstance(call, dict)] if isinstance(calls, list) else []
            self._add_response(key, at, calls, cwd)
        elif event == "SubagentStop" and key != MAIN:
            self._on_agent_stop(key, at, payload)
        elif event in ("Stop", "SessionEnd") and key == MAIN:
            self._finish(key, at, payload)

        if isinstance(cwd, str) and cwd:
            # Where the session started: Claude can move into one of the repos.
            self.state.setdefault("session_dir", cwd)
        if key == MAIN and self.turns:
            self._describe_turn(self.turns[-1], payload)

    @staticmethod
    def _describe_turn(turn: Dict[str, Any], payload: Dict[str, Any]) -> None:
        """Keep the turn's latest settings on its user row, where the trace
        metadata is read from. The prompt event does not carry all of them."""
        effort = payload.get("effort")
        for name, value in (
            ("effort", effort.get("level") if isinstance(effort, dict) else None),
            ("permissionMode", payload.get("permission_mode")),
        ):
            if isinstance(value, str) and value:
                turn["row"][name] = value
        fields = _pick(payload, TURN_FIELDS)
        if fields:
            turn["row"].setdefault("hookFields", {}).update(fields)
        tool_done = payload.get("hook_event_name") in ("PostToolUse", "PostToolUseFailure")
        cwd = payload.get("cwd")
        if isinstance(cwd, str) and cwd:
            # Every event has a cwd, but only a shell command works in it.
            if cwd != turn["cwd"] or (tool_done and payload.get("tool_name") == "Bash"):
                turn["used"].append(("dir", cwd))
            turn["cwd"] = cwd
        tool_input = payload.get("tool_input")
        if tool_done and isinstance(tool_input, dict):
            turn["used"].extend(
                ("text", tool_input[name]) for name in PATH_INPUTS if isinstance(tool_input.get(name), str)
            )

    def add_all(self, events: List[Dict[str, Any]]) -> None:
        events = [event for event in events if isinstance(event.get("payload"), dict)]
        # A foreground agent runs before its launch is reported as done, and
        # its first row is the launch prompt. Collect the launches first.
        for event in events:
            payload = event["payload"]
            response = payload.get("tool_response")
            if (
                payload.get("hook_event_name") == "PostToolUse"
                and payload.get("tool_name") in AGENT_TOOLS
                and isinstance(response, dict)
                and is_safe_id(response.get("agentId"))
            ):
                self.agents.setdefault(response["agentId"], {
                    "tool_use_id": payload.get("tool_use_id"),
                    "launched_by": MAIN,
                    "is_async": False,
                    **self._launch_input(payload.get("tool_input")),
                })
        for event in events:
            self.add(event.get("at") or now_iso(), event["payload"])
        self._notify_finished_agents()
        for turn in self.turns:
            turn["row"].update(get_git_fields(turn["used"], self.state.get("session_dir", "")))


def build_transcript(state_dir: Path, payload: Dict[str, Any]) -> Optional[Path]:
    """Add the recorded events to the session's transcript and return its path.

    The files follow Claude Code's own layout (<session>.jsonl, with subagents
    in <session>/subagents/), so the transcript pipeline needs no special case.
    Returns None when there is nothing to trace.
    """
    session_id = payload.get("session_id")
    if not is_safe_id(session_id):
        return None
    session_dir = state_dir / CLOUD_DIR_NAME / session_id
    transcript_path = session_dir / f"{session_id}.jsonl"
    subagent_dir = session_dir / session_id / "subagents"
    events_path = session_dir / "events.jsonl"
    state_path = session_dir / "builder.json"

    with _locked(session_dir):
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}
        builder = TranscriptBuilder(session_id, state)
        builder.add_all(_read_jsonl(events_path) + [{"at": now_iso(), "payload": payload}])

        for key, rows in builder.rows.items():
            _append_jsonl(transcript_path if key == MAIN else subagent_dir / f"agent-{key}.jsonl", rows)
        for agent_id, agent in builder.agents.items():
            if (subagent_dir / f"agent-{agent_id}.jsonl").exists():
                (subagent_dir / f"agent-{agent_id}.meta.json").write_text(json.dumps({
                    "toolUseId": agent["tool_use_id"],
                    "agentType": agent["agent_type"],
                    "description": agent["description"],
                }), encoding="utf-8")
        state_path.write_text(json.dumps(state), encoding="utf-8")
        events_path.unlink(missing_ok=True)

    return transcript_path if transcript_path.exists() else None


# ----------------- Recorder entry point -----------------
def _opt(name: str) -> str:
    return os.environ.get(name) or os.environ.get(f"CLAUDE_PLUGIN_OPTION_{name}") or ""


def _state_dir() -> Path:
    """Same directory as langfuse_hook.py, which reports a bad override."""
    default = Path.home() / ".claude" / "state"
    override = _opt("CC_LANGFUSE_STATE_DIR")
    if not override:
        return default
    try:
        candidate = Path(override).expanduser()
        if candidate.is_absolute():
            candidate.mkdir(parents=True, exist_ok=True)
            if os.access(candidate, os.W_OK | os.X_OK):
                return candidate
    except Exception:
        pass
    return default


def main() -> int:
    # Print nothing: for some events, stdout becomes context for Claude.
    try:
        # Without keys nothing is ever sent, so do not keep prompts on disk.
        if any(_opt(name) for name in ("LANGFUSE_SECRET_KEY", "CC_LANGFUSE_SECRET_KEY")):
            payload = json.loads(sys.stdin.read())
            if isinstance(payload, dict):
                record_event(_state_dir(), payload)
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
