from __future__ import annotations

import hashlib
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Any, Dict, Union
from src.core.config import settings
from src.core.logger import get_logger
import logging

base_logger = get_logger(name=__name__)


class FileToolError(Exception):
    """Base error for all file tool operations. Caught and returned to the
    LLM as a tool-result error string, never allowed to crash the node."""


class PathEscapeError(FileToolError):
    """Raised when a requested path resolves outside the toolkit's root_dir."""


class StaleReadError(FileToolError):
    """Raised when edit_file is called against a file that changed on disk
    since it was last read through this toolkit instance."""


class NotReadError(FileToolError):
    """Raised when edit_file is called on a file that was never read this
    session via this toolkit instance."""


class AmbiguousMatchError(FileToolError):
    """Raised when old_string matches more than once in the target file."""


class NoMatchError(FileToolError):
    """Raised when old_string does not appear in the target file at all."""


class InfrastructureError(Exception):
    """Raised when the host environment fails (e.g., Docker daemon down)."""
    pass


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _trim(text: str, limit: int = settings.coding_cycle_config.max_output_chars) -> str:
    """Cap subprocess output so a noisy command (pip install, find /) can't
    blow the context budget. Truncates the middle, keeps head and tail —
    errors are usually at the end, the command being run is clear from the
    start."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return (
        text[:half]
        + f"\n... [truncated {len(text) - limit} chars] ...\n"
        + text[-half:]
    )


@dataclass
class FileToolkit:
    """
    One instance per agent role per session (e.g. one for Coder, one for
    Tester, one for Manager), each constructed with the root_dir that scopes
    its access.

    Tracks per-file read state (`_read_hashes`) so edit_file can enforce
    read-before-edit and detect stale reads (the file changed on disk, e.g.
    by a concurrent wave-dispatch writer, since this toolkit last read it).
    """

    root_dir: str
    max_grep_results: int = 50
    role: str = ""
    denied_paths: set[str] = field(default_factory=set)
    _read_hashes: dict = field(default_factory=dict, init=False, repr=False)

    # Noise directories/files always hidden from list_directory and tree.
    _ALWAYS_IGNORED: frozenset = field(
        default=frozenset({
            "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
            ".git", ".tox", ".eggs", "*.egg-info",
        }),
        init=False, repr=False,
    )

    def __post_init__(self) -> None:
        self.root_dir = str(Path(self.root_dir).resolve())
        os.makedirs(self.root_dir, exist_ok=True)

        # Pre-flight infrastructure check
        try:
            subprocess.run(
                ["docker", "info"], 
                capture_output=True, 
                check=True, 
                timeout=5
            )
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            raise RuntimeError(
                "Fatal: Docker daemon is not running or not accessible. "
                "Please start Docker before running the agent."
            )

    # -------------------- path safety --------------------

    def _resolve(self, path: str, check_denied: bool = True) -> Path:
        """Resolve `path` relative to root_dir and verify it doesn't escape it."""
        try:
            candidate = (Path(self.root_dir) / path).resolve()
        except OSError as e:
            raise FileToolError(f"Invalid path format: {str(e)}")
        try:
            rel_candidate = candidate.relative_to(self.root_dir)
        except ValueError:
            raise PathEscapeError(
                f"Path '{path}' resolves outside the allowed root "
                f"'{self.root_dir}'. Refusing to access it."
            )
            
        if check_denied:
            for denied in self.denied_paths:
                try:
                    rel_candidate.relative_to(denied)
                    raise PermissionError(
                        f"Access to '{path}' is denied for role '{self.role}'. "
                        f"Path falls under restricted directory '{denied}'."
                    )
                except ValueError:
                    pass
                
        return candidate

    # -------------------- reset state --------------------
    # FIXME: This is currently never called. It MUST be called whenever the LLM's 
    # message history is wiped (e.g. state resets on new tasks). If we don't, 
    # the toolkit's internal read-hashes accumulate forever, causing the toolkit 
    # to allow edits to files the LLM has already forgotten (dropped from its context window).
    def _reset_read_state(self) -> None:
        """
        Clear all read-provenance tracking for this toolkit.

        Call this exactly when the caller's message history is also reset
        (i.e. when coder_task_done / tester_task_done fires and coder_messages
        / tester_messages get wiped) — NOT on any other cadence. The model's
        memory of file contents is scoped to its message history; this dict
        must be scoped to the same boundary, or edit_file can pass a
        read-before-edit check for a read the model itself no longer has in
        context.
        """
        self._read_hashes.clear()

    def _is_denied(self, abs_path: Path) -> bool:
        """Return True if abs_path falls under any denied path."""
        try:
            rel = abs_path.relative_to(self.root_dir)
        except ValueError:
            return False
        for denied in self.denied_paths:
            try:
                rel.relative_to(denied)
                return True
            except ValueError:
                pass
        return False

    # -------------------- read --------------------

    def read_file(
        self,
        path: str,
        offset: Optional[int] = None,
        limit: Optional[int] = 10,
    ) -> str:
        """
        Full read (offset/limit both None) or windowed read (1-indexed,
        inclusive of offset, returns up to `limit` lines from there).

        Every call records the file's current content hash, which is what
        edit_file later checks to enforce read-before-edit / stale-read
        detection. A windowed read is enough to satisfy that requirement —
        it does not require a prior full read of the same file.
        """
        logger = logging.LoggerAdapter(base_logger)
        logger.info(f"🛠️ Read file tool. path: {path}")

        target = self._resolve(path)
        if not target.is_file():
            raise FileToolError(f"'{path}' does not exist or is not a file.")

        data = target.read_bytes()
        self._read_hashes[str(target)] = _hash_bytes(data)

        lines = data.decode("utf-8", errors="replace").splitlines()
        total = len(lines)

        if offset is None and limit is None:
            selected = lines
            start_line = 1
        else:
            start_line = max(1, offset or 1)
            end_line = total if limit is None else min(total, start_line + limit - 1)
            selected = lines[start_line - 1 : end_line]

        numbered = "\n".join(
            f"{start_line + i:>5}\t{line}" for i, line in enumerate(selected)
        )
        header = f"# {path} (lines {start_line}-{start_line + len(selected) - 1} of {total})\n"
        return header + numbered if selected else header + "(empty range)"

    def list_directory(self, path: str = ".") -> str:
        """List immediate files and directories under `path`."""
        logger = logging.LoggerAdapter(base_logger)
        logger.info(f"🛠️ List Directory tool. path: {path}")

        target = self._resolve(path)
        if not target.is_dir():
            raise FileToolError(f"'{path}' does not exist or is not a directory.")
        entries = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name))
        
        lines = []
        for e in entries:
            if self._is_denied(e) or e.name in self._ALWAYS_IGNORED:
                continue
            if e.is_dir():
                lines.append(f"[dir]  {e.name}")
            else:
                try:
                    stat = e.stat()
                    size_bytes = stat.st_size
                    if size_bytes > 5 * 1024 * 1024:
                        lines.append(f"[file] {e.name} (~{size_bytes} bytes, too large to count lines)")
                    else:
                        text = e.read_text(encoding="utf-8", errors="ignore")
                        char_count = len(text)
                        line_count = len(text.splitlines())
                        lines.append(f"[file] {e.name} ({char_count} chars, {line_count} lines)")
                except Exception:
                    lines.append(f"[file] {e.name} (unreadable)")

        return "\n".join(lines) if lines else "(empty directory)"

    def tree(self, path: str = ".", max_depth: int = 3) -> str:
        """Show the tree architecture of the given path."""
        logger = logging.LoggerAdapter(base_logger)
        logger.info(f"🛠️ Tree tool. path: {path}")

        target = self._resolve(path)
        if not target.is_dir():
            raise FileToolError(f"'{path}' does not exist or is not a directory.")

        def _build_tree(dir_path: Path, current_depth: int, prefix: str = "") -> List[str]:
            if current_depth > max_depth:
                return [f"{prefix}└── ... (max depth {max_depth} reached)"]
            
            try:
                all_entries = sorted(dir_path.iterdir(), key=lambda p: (p.is_file(), p.name))
            except PermissionError:
                return [f"{prefix}└── ... (permission denied)"]

            entries = [e for e in all_entries if not self._is_denied(e) and e.name not in self._ALWAYS_IGNORED]

            lines = []
            for i, entry in enumerate(entries):
                is_last = (i == len(entries) - 1)
                connector = "└── " if is_last else "├── "
                
                if entry.is_dir():
                    lines.append(f"{prefix}{connector}{entry.name}/")
                    extension = "    " if is_last else "│   "
                    lines.extend(_build_tree(entry, current_depth + 1, prefix + extension))
                else:
                    lines.append(f"{prefix}{connector}{entry.name}")
            
            return lines

        tree_lines = [f"{target.name}/"]
        tree_lines.extend(_build_tree(target, 1))
        
        output = "\n".join(tree_lines)
        return _trim(output)

    # -------------------- write --------------------

    def write_file(self, path: str, content: str) -> str:
        """Create or fully overwrite a file. Updates the read-hash so an
        immediate edit_file call on the same content succeeds (writing
        counts as knowing the current state).

        Uses explicit flush + fsync before returning so the Docker bind-mount
        sees the complete file when run_code executes immediately after.
        (Path.write_bytes() returns as soon as the OS page-cache accepts the
        write, which can be before trailing bytes are visible to the container.)

        Batching with run_code: if you are writing a scratch or verification
        script, you may include a run_code call for it in the same response.
        The tool executor guarantees write_file finishes
        before run_code starts — there is no race condition.
        """
        logger = logging.LoggerAdapter(base_logger)
        logger.info(f"🛠️ Write file tool. path: {path}")

        target = self._resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode("utf-8")
        with open(target, "wb") as f:
            f.write(data)
            f.flush()       # push Python's internal buffer → OS kernel buffer
            os.fsync(f.fileno())  # push kernel buffer → storage (visible to Docker)
        self._read_hashes[str(target)] = _hash_bytes(data)
        line_count = len(content.splitlines())
        return f"Wrote {line_count} lines ({len(data)} bytes) to '{path}'."

    def delete_file(self, paths: Union[str, List[str]]) -> str:
        """Delete one or more files."""
        logger = logging.LoggerAdapter(base_logger)
        logger.info(f"🛠️ Delete file tool. paths: {paths}")

        if isinstance(paths, str):
            paths = [paths]

        deleted = []
        for p in paths:
            target = self._resolve(p)
            if not target.is_file():
                raise FileToolError(f"'{p}' does not exist or is not a file.")
            target.unlink()
            self._read_hashes.pop(str(target), None)
            deleted.append(p)
            
        if len(deleted) == 1:
            return f"Deleted '{deleted[0]}'."
        return f"Deleted {len(deleted)} files: {', '.join(deleted)}."

    # -------------------- edit --------------------

    def _check_read_before_edit(self, target: Path) -> bytes:
        """Shared precondition check for edit_file / multi_edit."""
        if not target.is_file():
            raise FileToolError(f"'{target}' does not exist or is not a file.")
        current = target.read_bytes()
        key = str(target)
        if key not in self._read_hashes:
            raise NotReadError(
                f"'{target.name}' has not been read yet in this session. "
                "Call read_file on it before editing."
            )
        if self._read_hashes[key] != _hash_bytes(current):
            raise StaleReadError(
                f"'{target.name}' has changed on disk since it was last read "
                "(likely edited by another task or process). Re-read the file "
                "before editing to avoid overwriting those changes."
            )
        return current

    def edit_file(self, path: str, old_string: str, new_string: str) -> str:
        """
        Exact-match string replacement. old_string must be a verbatim copy
        of text the caller already read (including whitespace/indentation) —
        this tool does no formatting or reindentation of its own.

        Fails loudly rather than guessing:
          - NoMatchError if old_string isn't found at all
          - AmbiguousMatchError if it's found more than once (caller should
            retry with more surrounding context to make it unique)
        """
        logger = logging.LoggerAdapter(base_logger)
        logger.info(f"🛠️ Edit file tool. path: {path}")

        target = self._resolve(path)
        current = self._check_read_before_edit(target)
        text = current.decode("utf-8", errors="replace")

        count = text.count(old_string)
        if count == 0:
            raise NoMatchError(
                f"old_string not found in '{path}'. It must match the file's "
                "current content exactly, including whitespace."
            )
        if count > 1:
            raise AmbiguousMatchError(
                f"old_string matches {count} locations in '{path}'. "
                "Include more surrounding lines to make it unique."
            )

        new_text = text.replace(old_string, new_string, 1)
        new_data = new_text.encode("utf-8")
        target.write_bytes(new_data)
        self._read_hashes[str(target)] = _hash_bytes(new_data)
        return f"Edited '{path}' (1 replacement)."

    def multi_edit(self, path: str, edits: Dict[str, str]) -> str:
        """
        Apply a batch of old_string -> new_string edits to one file
        atomically: every edit is validated in sequence against an in-memory
        copy first (each old_string must be found exactly once, considering
        prior edits in the batch already applied). Nothing is written to
        disk unless the entire batch succeeds.
        """
        logger = logging.LoggerAdapter(base_logger)
        logger.info(f"🛠️ Multi edit tool. path: {path}")

        target = self._resolve(path)
        current = self._check_read_before_edit(target)
        text = current.decode("utf-8", errors="replace")

        for i, (old_string, new_string) in enumerate(edits.items()):

            count = text.count(old_string)
            if count == 0:
                raise NoMatchError(
                    f"Edit {i + 1}/{len(edits)}: old_string not found in "
                    f"'{path}' (batch aborted, nothing written)."
                )
            if count > 1:
                raise AmbiguousMatchError(
                    f"Edit {i + 1}/{len(edits)}: old_string matches {count} "
                    f"locations in '{path}' (batch aborted, nothing written)."
                )
            text = text.replace(old_string, new_string, 1)

        new_data = text.encode("utf-8")
        target.write_bytes(new_data)
        self._read_hashes[str(target)] = _hash_bytes(new_data)
        return f"Applied {len(edits)} edits to '{path}'."

    # -------------------- search --------------------

    def grep(self, pattern: str, path: str = ".", regex: bool = False, context: int = 2) -> str:
        """
        Search file contents under `path` for `pattern`. Plain substring
        match by default; set regex=True for a regex pattern. Returns up to
        self.max_grep_results matching lines, each shown with `context` lines
        of surrounding context (default 2) in ripgrep style.

        Answers a different question than read_file: "where is this" rather
        than "show me this known location". Reuses _resolve for the same
        root_dir path-safety guarantee as every other method here.
        """
        logger = logging.LoggerAdapter(base_logger)
        logger.info(f"🛠️ Grep tool. path: {path}")

        base = self._resolve(path, check_denied=False)
        if not base.exists():
            raise FileToolError(f"'{path}' does not exist.")

        matcher = re.compile(pattern) if regex else None
        blocks: List[str] = []   # one entry per file that has matches
        match_count = 0
        truncated = False

        files = [base] if base.is_file() else sorted(base.rglob("*"))
        for f in files:
            if not f.is_file():
                continue
            try:
                text = f.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            file_lines = text.splitlines()
            line_count = len(file_lines)
            rel = f.relative_to(self.root_dir)

            # Collect 0-based indices of matching lines
            match_indices: List[int] = []
            for i, line in enumerate(file_lines):
                hit = bool(matcher.search(line)) if regex else (pattern in line)
                if hit:
                    if match_count >= self.max_grep_results:
                        truncated = True
                        break
                    match_indices.append(i)
                    match_count += 1

            if not match_indices:
                continue

            # Build context windows, merging overlapping ranges
            # Each range: [start, end] inclusive, 0-based
            ranges: List[Tuple[int, int]] = []
            for idx in match_indices:
                lo = max(0, idx - context)
                hi = min(line_count - 1, idx + context)
                if ranges and lo <= ranges[-1][1] + 1:
                    ranges[-1] = (ranges[-1][0], max(ranges[-1][1], hi))
                else:
                    ranges.append((lo, hi))

            match_set = set(match_indices)
            file_header = f"{rel} ({line_count} lines)"
            file_parts: List[str] = [file_header]
            for r_idx, (lo, hi) in enumerate(ranges):
                if r_idx > 0:
                    file_parts.append("--")
                for i in range(lo, hi + 1):
                    prefix = "→" if i in match_set else " "
                    file_parts.append(f"  {prefix} {i + 1:>4} | {file_lines[i]}")

            blocks.append("\n".join(file_parts))

            if truncated:
                break

        if not blocks:
            return f"No matches for '{pattern}' under '{path}'."
        out = "\n\n".join(blocks)
        if truncated:
            out += (
                f"\n... truncated at {self.max_grep_results} matches. "
                "Narrow the pattern or path to see more."
            )
        return out

    # -------------------- execution --------------------

    def bash(self, command: str, trim_output: bool = True, timeout: int = 120) -> str:
        """
        Run a shell command in a disposable Docker container, bind-mounted
        to root_dir at /workspace (so `cd tasks/task_042 && ...` works — no
        separate cwd param, the command string handles it).

        Manager-only. Any arbitrary command could change files on disk (sed, mv,
        a script, etc.). After execution (success, failure, or timeout), tracked
        read state is checked against disk: hashes are invalidated only for files
        whose content changed or were deleted. Files left unchanged retain their
        tracked read state.
        """
        logger = logging.LoggerAdapter(base_logger)
        logger.info(f"🛠️ Bash tool. command: {command}")

        docker_cmd = [
            "docker", "run", "--rm",
            "--user", "1000:1000",  # non-root inside the container
            "-v", f"{self.root_dir}:/workspace",
            "-w", "/workspace",
            "-e", "PYTHONPATH=/workspace",
            "--memory=512m", "--cpus=1", "--pids-limit=100",
            settings.coding_cycle_config.sandbox_image,
            "timeout", str(timeout), "bash", "-c", command,
        ]
        try:
            result = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                # host-level backstop, in case the container-internal `timeout`
                # itself fails to fire (e.g. docker daemon hang)
                timeout=timeout + 10,
            )

            # Intercept Docker daemon failures
            if result.returncode == 125 or "Cannot connect to the Docker daemon" in result.stderr:
                raise InfrastructureError(f"Host infrastructure failure: {result.stderr.strip()}")

            stdout = _trim(result.stdout) if trim_output else result.stdout
            stderr = _trim(result.stderr) 
            return (
                f"$ {_trim(command, limit=200)}\n"
                f"exit_code: {result.returncode}\n"
                f"stdout:\n{stdout}\n"
                f"stderr:\n{stderr}"
            )
        except subprocess.TimeoutExpired:
            return (
                f"$ {_trim(command, limit=200)}\n"
                f"ERROR: command exceeded {timeout}s and was killed "
                "(host-level timeout — the container may not have exited cleanly)."
            )
        finally:
            # Selective invalidation: check all tracked files; only remove
            # hashes for files that were deleted or modified on disk.
            for file_path_str in list(self._read_hashes.keys()):
                p = Path(file_path_str)
                if not p.is_file():
                    self._read_hashes.pop(file_path_str, None)
                else:
                    try:
                        current_data = p.read_bytes()
                        if _hash_bytes(current_data) != self._read_hashes[file_path_str]:
                            self._read_hashes.pop(file_path_str, None)
                    except Exception:
                        self._read_hashes.pop(file_path_str, None)

    def execute_python_code(self, code: str, timeout: int = 60) -> str:
        """
        Run a Python snippet in the sandbox by piping it to standard input.
        """
        logger = logging.LoggerAdapter(base_logger)
        snippet = code.strip().split('\n')[0][:50] + "..." if code else ""
        logger.info(f"🛠️ Execute python code tool (stdin). snippet: {snippet}")
        
        try:
            docker_cmd = [
                "docker", "run", "--rm", "-i",
                "--user", "1000:1000",
                "-v", f"{self.root_dir}:/workspace",
                "-w", "/workspace",
                "-e", "PYTHONPATH=/workspace",
                "--memory=512m", "--cpus=1", "--pids-limit=100",
                settings.coding_cycle_config.sandbox_image,
                "timeout", str(timeout), "python", "-"
            ]
            
            result = subprocess.run(
                docker_cmd,
                input=code,
                capture_output=True,
                text=True,
                timeout=timeout + 10,
            )
            
            if result.returncode == 125 or "Cannot connect to the Docker daemon" in result.stderr:
                raise InfrastructureError(f"Host infrastructure failure: {result.stderr.strip()}")

            stdout = _trim(result.stdout)
            stderr = _trim(result.stderr)
            return (
                f"$ python <scratch_script>\n"
                f"exit_code: {result.returncode}\n"
                f"stdout:\n{stdout}\n"
                f"stderr:\n{stderr}"
            )
        except subprocess.TimeoutExpired:
            return f"ERROR: command exceeded {timeout}s and was killed."
        finally:
            # Invalidate tracked read-hashes just like run_code
            for file_path_str in list(self._read_hashes.keys()):
                p = Path(file_path_str)
                if not p.is_file():
                    self._read_hashes.pop(file_path_str, None)
                else:
                    try:
                        new_hash = hashlib.sha256(p.read_bytes()).hexdigest()
                        self._read_hashes[file_path_str] = new_hash
                    except Exception:
                        self._read_hashes.pop(file_path_str, None)


    def run_code(self, path: str, runner: str = "python", trim_output: bool =True, timeout: int = 60) -> str:
            """
            Run an executable file (e.g., a Python script, a bash script, or a pytest suite) in a disposable Docker container.
            This tool is strictly for running files. Do NOT use it to execute raw bash commands.
            For example, if runner='bash', path must be a script file (e.g., 'script.sh'), not a directory or a command string.
            Narrower trust boundary than bash tool: no shell interpolation, just `<runner> <path>`.
            """
            logger = logging.LoggerAdapter(base_logger)
            logger.info(f"🛠️ Run code tool. path: {path}. runner: {runner}.")
            
            target = self._resolve(path)
            if not target.exists():
                raise FileToolError(f"'{path}' does not exist.")

            if runner not in ("python", "python3", "pytest", "bash", "sh"):
                # ! We are hardcoding the options here. Maybe not a good design decision
                raise FileToolError(
                    f"Invalid runner '{runner}'. Must be one of: python, pytest, bash, sh."
                )

            rel_path = str(target.relative_to(self.root_dir))
            
            docker_cmd = [
                "docker", "run", "--rm",
                "--user", "1000:1000",
                "-v", f"{self.root_dir}:/workspace",
                "-w", "/workspace",
                "-e", "PYTHONPATH=/workspace",
                "--memory=512m", "--cpus=1", "--pids-limit=100",
                settings.coding_cycle_config.sandbox_image,
                "timeout", str(timeout), runner, rel_path
            ]
            try:
                result = subprocess.run(
                    docker_cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout + 10,
                )

                if result.returncode == 125 or "Cannot connect to the Docker daemon" in result.stderr:
                    raise InfrastructureError(f"Host infrastructure failure: {result.stderr.strip()}")

                stdout = _trim(result.stdout) if trim_output else result.stdout
                stderr = _trim(result.stderr)
                return (
                    f"$ {runner} {rel_path}\n"
                    f"exit_code: {result.returncode}\n"
                    f"stdout:\n{stdout}\n"
                    f"stderr:\n{stderr}"
                )
            except subprocess.TimeoutExpired:
                return (
                    f"$ {runner} {rel_path}\n"
                    f"ERROR: command exceeded {timeout}s and was killed."
                )
            finally:
                # Code execution could create outputs/modify files (e.g. models, logs).
                # We invalidate tracked read-hashes just like we do in bash.
                for file_path_str in list(self._read_hashes.keys()):
                    p = Path(file_path_str)
                    if not p.is_file():
                        self._read_hashes.pop(file_path_str, None)
                    else:
                        try:
                            current_data = p.read_bytes()
                            if _hash_bytes(current_data) != self._read_hashes[file_path_str]:
                                self._read_hashes.pop(file_path_str, None)
                        except OSError:
                            self._read_hashes.pop(file_path_str, None)

    def run_python_snippet(self, code: str, timeout: int = 60, trim_output: bool = True) -> str:
        """
        Execute an inline Python snippet securely via stdin piping in the Docker container.
        Eliminates the need to manually create and delete scratch files.
        """
        logger = logging.LoggerAdapter(base_logger)
        logger.info("🛠️ Run Python snippet tool.")
        
        docker_cmd = [
            "docker", "run", "--rm", "-i",
            "--user", "1000:1000",
            "-v", f"{self.root_dir}:/workspace",
            "-w", "/workspace",
            "-e", "PYTHONPATH=/workspace",
            "--memory=512m", "--cpus=1", "--pids-limit=100",
            settings.coding_cycle_config.sandbox_image,
            "timeout", str(timeout), "python3", "-"
        ]
        
        try:
            result = subprocess.run(
                docker_cmd,
                input=code,
                capture_output=True,
                text=True,
                timeout=timeout + 10,
            )

            if result.returncode == 125 or "Cannot connect to the Docker daemon" in result.stderr:
                raise InfrastructureError(f"Host infrastructure failure: {result.stderr.strip()}")

            stdout = _trim(result.stdout) if trim_output else result.stdout
            stderr = _trim(result.stderr)
            return (
                f"$ python3 -c '...'\n"
                f"exit_code: {result.returncode}\n"
                f"stdout:\n{stdout}\n"
                f"stderr:\n{stderr}"
            )
        except subprocess.TimeoutExpired:
            return (
                f"$ python3 -c '...'\n"
                f"ERROR: command exceeded {timeout}s and was killed."
            )
        finally:
            # Code execution could create outputs/modify files (e.g. models, logs).
            # We invalidate tracked read-hashes just like we do in bash.
            for file_path_str in list(self._read_hashes.keys()):
                p = Path(file_path_str)
                if not p.is_file():
                    self._read_hashes.pop(file_path_str, None)
                else:
                    try:
                        current_data = p.read_bytes()
                        if _hash_bytes(current_data) != self._read_hashes[file_path_str]:
                            self._read_hashes.pop(file_path_str, None)
                    except OSError:
                        self._read_hashes.pop(file_path_str, None)