"""Cloud sessions run hooks with an empty transcript_path and no file on disk."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import cloud_transcript
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SESSION = "0a3d7868-82ab-5151-a5c1-26841c6c1f85"


class CloudSession:
    """Replays hook payloads the way Claude Code sends them in a cloud session."""

    def __init__(self, hook_module, langfuse, state_dir):
        self.hook = hook_module
        self.langfuse = langfuse
        self.state_dir = state_dir
        self.second = 0

    def payload(self, event, **fields):
        return {
            "session_id": SESSION,
            "transcript_path": "",
            "cwd": "/home/user/repo",
            "hook_event_name": event,
            **fields,
        }

    def record(self, event, **fields):
        self.second += 1
        at = f"2026-12-24T10:00:{self.second:02d}+00:00"
        assert cloud_transcript.record_event(self.state_dir, self.payload(event, **fields), at)

    def tool(self, tool_use_id, name, tool_input, response, *, failed=False, **fields):
        self.record(
            "PostToolUseFailure" if failed else "PostToolUse",
            tool_use_id=tool_use_id, tool_name=name, tool_input=tool_input, duration_ms=500,
            **({"error": response} if failed else {"tool_response": response}), **fields,
        )

    def batch(self, *calls, **fields):
        self.record("PostToolBatch", tool_calls=[
            {"tool_use_id": i, "tool_name": n, "tool_input": a, "tool_response": r}
            for i, n, a, r in calls
        ], **fields)

    def finish(self, event="Stop", **fields):
        payload = self.payload(event, **fields)
        context = self.hook.get_session_id_and_transcript_path(payload)
        if context is None:
            return None
        config = self.hook.LangfuseConfig("public", "secret", "https://example.test", None)
        self.hook.emit_new_turns_from_transcript(
            self.langfuse, config, *context,
            flush_deferred_agent_turns=self.hook.is_session_end_hook_payload(payload),
        )
        return context[1]

    def named(self, prefix):
        return [o for o in self.langfuse.observations if o.name.startswith(prefix)]


@pytest.fixture
def cloud(hook_module, fake_langfuse, isolated_hook_state):
    return CloudSession(hook_module, fake_langfuse, isolated_hook_state)


def test_turn_with_tools_is_traced_at_stop(cloud, monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_REMOTE_SESSION_ID", "cse_abc")
    cloud.record("UserPromptSubmit", prompt="List the files")
    cloud.record("MessageDisplay", message_id="m1", index=0, delta="Let me ")
    cloud.record("MessageDisplay", message_id="m1", index=1, delta="look.")
    cloud.tool("t1", "Bash", {"command": "ls"}, {"stdout": "a.txt"}, model="claude-opus-5-6[1m]")
    cloud.tool("t2", "Bash", {"command": "false"}, "Exit code 1", failed=True)
    cloud.batch(("t1", "Bash", {"command": "ls"}, "a.txt"), ("t2", "Bash", {"command": "false"}, "Exit code 1"))
    cloud.record("MessageDisplay", message_id="m2", index=0, delta="There is a.txt.")
    cloud.finish(last_assistant_message="There is a.txt.")

    (root,) = cloud.named("Conversational Turn")
    assert root.kwargs["input"]["content"] == "List the files"
    assert root.output["content"] == "There is a.txt."
    metadata = root.kwargs["metadata"]
    assert metadata["transcript_source"] == "hook-events"
    assert metadata["cloud_session_url"] == "https://claude.ai/code/session_abc"
    assert metadata["project"] == "repo"

    first, last = cloud.named("LLM Call")
    assert first.kwargs["model"] == "claude-opus-5-6"
    assert "Let me look." in json.dumps(first.kwargs["output"])
    assert "There is a.txt." in json.dumps(last.kwargs["output"])

    ok, failed = [o for o in cloud.langfuse.observations if o.as_type == "tool"]
    assert ok.output == "a.txt"
    assert ok.end_time - ok._otel_span.start_time == 500_000_000
    assert failed.kwargs["level"] == "ERROR"


def test_turns_are_sent_once_and_in_separate_traces(cloud):
    for number in (1, 2):
        cloud.record("UserPromptSubmit", prompt=f"question {number}")
        cloud.finish(last_assistant_message=f"answer {number}")
        # A Stop hook that continues the turn makes Stop fire again.
        cloud.finish(last_assistant_message=f"answer {number}")
    cloud.finish("SessionEnd")

    roots = cloud.named("Conversational Turn")
    assert [r.kwargs["input"]["content"] for r in roots] == ["question 1", "question 2"]
    assert [r.output["content"] for r in roots] == ["answer 1", "answer 2"]
    assert len(cloud.named("LLM Call")) == 2


def test_missing_prompt_still_traces_the_answer(cloud):
    cloud.finish(last_assistant_message="answer")

    (root,) = cloud.named("Conversational Turn")
    assert root.kwargs["input"]["content"] == cloud_transcript.MISSING_PROMPT_TEXT
    assert root.output["content"] == "answer"


def test_tool_without_batch_event_is_kept(cloud):
    cloud.record("UserPromptSubmit", prompt="go")
    cloud.tool("t1", "Bash", {"command": "ls"}, {"stdout": "a.txt"})
    cloud.finish(last_assistant_message="done")

    assert len([o for o in cloud.langfuse.observations if o.as_type == "tool"]) == 1
    assert cloud.named("Conversational Turn")[0].output["content"] == "done"


AGENT_INPUT = {"prompt": "Find it", "description": "Search", "subagent_type": "Explore"}


def _run_agent(cloud):
    agent = {"agent_id": "a1", "agent_type": "Explore"}
    cloud.tool("s1", "Grep", {"pattern": "x"}, "hit", **agent)
    cloud.batch(("s1", "Grep", {"pattern": "x"}, "hit"), **agent)
    cloud.record("SubagentStop", last_assistant_message="Found it", **agent)


def _assert_agent_traced(cloud):
    (span,) = cloud.named("Subagent: Search")
    assert span.kwargs["input"]["content"] == "Find it"
    assert span.output["content"] == "Found it"
    (tool,) = [o for o in cloud.langfuse.observations if o._otel_span.parent is span._otel_span and o.as_type == "tool"]
    assert tool.output == "hit"


def test_foreground_subagent_is_nested(cloud):
    cloud.record("UserPromptSubmit", prompt="search")
    _run_agent(cloud)
    cloud.tool("t1", "Agent", AGENT_INPUT, {"status": "completed", "agentId": "a1"})
    cloud.batch(("t1", "Agent", AGENT_INPUT, "Found it"))
    cloud.finish(last_assistant_message="It is there")

    _assert_agent_traced(cloud)


def test_background_subagent_holds_the_turn_until_it_stops(cloud):
    cloud.record("UserPromptSubmit", prompt="search")
    cloud.tool("t1", "Agent", AGENT_INPUT, {"status": "async_launched", "agentId": "a1"})
    cloud.batch(("t1", "Agent", AGENT_INPUT, "Async agent launched successfully"))
    cloud.finish(last_assistant_message="Started")
    assert cloud.langfuse.observations == []

    _run_agent(cloud)
    cloud.finish(last_assistant_message="It is there")

    _assert_agent_traced(cloud)
    (root,) = cloud.named("Conversational Turn")
    assert root.output["content"] == "It is there"


def test_payload_with_transcript_is_not_recorded(isolated_hook_state):
    payload = {"session_id": SESSION, "transcript_path": "/x.jsonl", "hook_event_name": "UserPromptSubmit"}
    assert not cloud_transcript.record_event(isolated_hook_state, payload)
    assert not isolated_hook_state.exists()


@pytest.mark.parametrize("session_id", ["../../etc", "a/b", "", None, 3])
def test_unsafe_session_id_writes_nothing(hook_module, isolated_hook_state, session_id):
    payload = {"session_id": session_id, "transcript_path": "", "hook_event_name": "Stop"}
    assert not cloud_transcript.record_event(isolated_hook_state, payload)
    assert hook_module.get_session_id_and_transcript_path(payload) is None
    assert not (isolated_hook_state / cloud_transcript.CLOUD_DIR_NAME).exists()


@pytest.mark.skipif(sys.platform == "win32", reason="hook command is a POSIX shell command")
@pytest.mark.parametrize(
    ("remote", "key", "recorded"),
    [("true", "sk", True), ("", "sk", False), ("true", "", False)],
)
def test_registered_command_records_only_in_configured_cloud_sessions(tmp_path, remote, key, recorded):
    hooks = json.loads((REPO_ROOT / "hooks" / "hooks.json").read_text())["hooks"]
    command = hooks["UserPromptSubmit"][0]["hooks"][0]["command"]
    env = {
        "PATH": os.environ["PATH"],
        "CLAUDE_PLUGIN_ROOT": str(REPO_ROOT),
        "CC_LANGFUSE_STATE_DIR": str(tmp_path),
        "CLAUDE_CODE_REMOTE": remote,
        "LANGFUSE_SECRET_KEY": key,
    }
    payload = {"session_id": SESSION, "transcript_path": "", "hook_event_name": "UserPromptSubmit", "prompt": "hi"}
    result = subprocess.run(["sh", "-c", command], input=json.dumps(payload), env=env, capture_output=True, text=True)

    assert (result.returncode, result.stdout) == (0, "")
    events = tmp_path / cloud_transcript.CLOUD_DIR_NAME / SESSION / "events.jsonl"
    assert events.exists() is recorded


def _git_repo(path, remote):
    path.mkdir(parents=True)
    for args in (["init", "-q", "-b", "feat/x"], ["remote", "add", "origin", remote]):
        subprocess.run(["git", "-C", str(path), *args], check=True)
    return str(path)


def _metadata(cloud):
    return cloud.named("Conversational Turn")[-1].kwargs["metadata"]


def test_turn_settings_and_repository_are_in_the_metadata(cloud, tmp_path):
    repo = _git_repo(tmp_path / "work" / "app", "https://user:s3cret@github.com/acme/app.git")
    home = str(tmp_path / "work")
    _git_repo(tmp_path / "work" / "other", "https://github.com/acme/other")

    cloud.record("UserPromptSubmit", prompt="go", permission_mode="auto", cwd=home)
    cloud.tool("t1", "Bash", {"command": "ls"}, "x", cwd=repo)
    # Back in a folder that is not a repo: the one used during the turn counts.
    cloud.finish(last_assistant_message="done", effort={"level": "high"}, permission_mode="plan", cwd=home)

    metadata = _metadata(cloud)
    assert metadata["repository"] == "acme/app"
    assert metadata["git_branch"] == "feat/x"
    assert metadata["effort"] == "high"
    assert metadata["permission_mode"] == "plan"
    assert "s3cret" not in json.dumps([o.kwargs for o in cloud.langfuse.observations], default=str)


def _two_repos(tmp_path):
    home = tmp_path / "home"
    app = _git_repo(home / "app", "https://user:s3cret@github.com/acme/app.git")
    lib = _git_repo(home / "lib-clone", "git@github.com:acme/lib.git")
    subprocess.run(["git", "-C", lib, "switch", "-q", "-c", "fix/y"], check=True)
    return str(home), app, lib


def test_repository_inside_the_session_folder_is_used_only_when_unambiguous(cloud, tmp_path):
    home = tmp_path / "home"
    _git_repo(home / "app", "git@github.com:acme/app.git")
    cloud.record("UserPromptSubmit", prompt="one", cwd=str(home))
    cloud.finish(last_assistant_message="a", cwd=str(home))
    assert _metadata(cloud)["repository"] == "acme/app"
    assert "repositories" not in _metadata(cloud)

    # A repository added during the session: no way to tell which one is meant.
    _git_repo(home / "other", "https://github.com/acme/other")
    cloud.record("UserPromptSubmit", prompt="two", cwd=str(home))
    cloud.finish(last_assistant_message="b", cwd=str(home))
    metadata = _metadata(cloud)
    assert "repository" not in metadata
    assert "git_branch" not in metadata
    assert metadata["project"] == "app+other"
    assert metadata["repositories"] == ["acme/app", "acme/other"]


@pytest.mark.parametrize(
    ("tool", "tool_input"),
    [
        ("Edit", {"file_path": "{lib}/src/new/a.py"}),
        ("Bash", {"command": "git -C {app} log; cd {lib} && make"}),
    ],
)
def test_turn_repository_is_the_last_one_a_tool_touched(cloud, tmp_path, tool, tool_input):
    home, app, lib = _two_repos(tmp_path)
    tool_input = {key: value.format(app=app, lib=lib) for key, value in tool_input.items()}
    cloud.record("UserPromptSubmit", prompt="go", cwd=home)
    cloud.tool("t1", "Read", {"file_path": f"{app}/README.md"}, "x", cwd=home)
    cloud.tool("t2", tool, tool_input, "x", cwd=home)
    # Neither a similar folder name nor text that quotes a path is a use of it.
    cloud.tool("t3", "Bash", {"command": f"ls {app}-old"}, "x", cwd=home)
    cloud.tool("t4", REPLY, {"text": f"See {app}/README.md"}, "x", cwd=home)
    cloud.finish(last_assistant_message="done", cwd=home)

    metadata = _metadata(cloud)
    assert (metadata["repository"], metadata["git_branch"]) == ("acme/lib", "fix/y")
    assert metadata["project"] == "app+lib"
    assert metadata["repositories"] == ["acme/app", "acme/lib"]
    assert "s3cret" not in json.dumps(metadata, default=str)


def test_project_stays_the_same_when_claude_moves_into_one_repository(cloud, tmp_path):
    home, app, lib = _two_repos(tmp_path)
    cloud.record("UserPromptSubmit", prompt="one", cwd=home)
    cloud.tool("t1", "Bash", {"command": "cd app"}, "", cwd=app)
    cloud.finish(last_assistant_message="a", cwd=app)
    # The next turn starts inside app, and edits a file of the other one.
    cloud.record("UserPromptSubmit", prompt="two", cwd=app)
    cloud.tool("t2", "Edit", {"file_path": f"{lib}/a.py"}, "x", cwd=app)
    cloud.finish(last_assistant_message="b", cwd=app)

    first, second = [turn.kwargs["metadata"] for turn in cloud.named("Conversational Turn")]
    assert first["project"] == second["project"] == "app+lib"
    assert first["repository"] == "acme/app"
    assert second["repository"] == "acme/lib"


def test_hook_fields_are_kept_as_objects(cloud):
    server = {"name": "linear", "source": "user"}
    task = {"id": "b1", "type": "shell", "status": "running"}
    cloud.record("UserPromptSubmit", prompt="go", prompt_id="p1", attachments=[{"type": "image"}])
    cloud.tool("t1", "mcp__linear__get", {"id": 1}, [{"type": "text", "text": '{"title": "Bug"}'}], mcp_server=server)
    cloud.batch(("t1", "mcp__linear__get", {"id": 1}, [{"type": "text", "text": '{"title": "Bug"}'}]))
    cloud.finish(last_assistant_message="ok", background_tasks=[task], session_crons=[],
                 context_window={"context_window_size": 200000})

    assert _metadata(cloud)["hook"] == {
        "prompt_id": "p1",
        "attachments": [{"type": "image"}],
        "background_tasks": [task],
        "context_window": {"context_window_size": 200000},
    }
    (tool,) = [o for o in cloud.langfuse.observations if o.as_type == "tool"]
    assert tool.kwargs["metadata"]["hook"] == {"duration_ms": 500, "mcp_server": server}
    assert tool.kwargs["input"] == {"id": 1}
    assert tool.output == {"title": "Bug"}


REPLY = "mcp__hearthbot__post_message"


def _reply(cloud, tool_use_id, text, *, failed=False):
    cloud.tool(tool_use_id, REPLY, {"text": text}, "error" if failed else {"message_id": "m"}, failed=failed)
    cloud.batch((tool_use_id, REPLY, {"text": text}, "ok"))


def test_reply_sent_with_a_tool_is_the_output_text(cloud):
    # In a project, Claude answers with a tool and writes no text of its own.
    cloud.record("UserPromptSubmit", prompt="hi")
    cloud.tool("t1", "Bash", {"command": "ls"}, {"stdout": "x"})
    cloud.batch(("t1", "Bash", {"command": "ls"}, "x"))
    _reply(cloud, "t2", "Here is the answer")
    cloud.finish()

    tool_only, reply = cloud.named("LLM Call")
    assert "content" not in tool_only.kwargs["output"]
    assert reply.kwargs["output"]["content"] == "Here is the answer"
    assert reply.kwargs["metadata"]["assistant_text"]["source"] == [REPLY]
    (root,) = cloud.named("Conversational Turn")
    assert root.output["content"] == "Here is the answer"


def test_turn_output_is_the_last_delivered_reply(cloud):
    cloud.record("UserPromptSubmit", prompt="hi")
    _reply(cloud, "t1", "Working on it")
    _reply(cloud, "t2", "Done")
    _reply(cloud, "t3", "Never arrived", failed=True)
    cloud.finish(last_assistant_message="Text nobody sees")

    assert cloud.named("Conversational Turn")[0].output["content"] == "Done"


def test_project_is_the_repository_name_when_known(cloud, tmp_path):
    _git_repo(tmp_path / "user" / "app-clone", "https://github.com/acme/app")
    cloud.record("UserPromptSubmit", prompt="hi", cwd=str(tmp_path / "user"))
    cloud.finish(last_assistant_message="a", cwd=str(tmp_path / "user"))

    assert _metadata(cloud)["project"] == "app"
