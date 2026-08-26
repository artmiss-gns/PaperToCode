"""
Quick sanity tests for FileToolkit / SearchToolkit — targeting the specific
design guarantees we discussed, not general coverage:
  - ambiguous old_string is rejected, not guessed
  - editing before reading is rejected
  - editing after the file changed on disk (stale read) is rejected
  - multi_edit is all-or-nothing
  - path traversal outside root_dir is blocked
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.agents.tools.file_ops import (
    FileToolkit,
    AmbiguousMatchError,
    NotReadError,
    StaleReadError,
    NoMatchError,
    PathEscapeError,
)


def check(label, fn):
    try:
        fn()
        print(f"PASS: {label}")
    except AssertionError as e:
        print(f"FAIL: {label} -> {e}")
    except Exception as e:
        print(f"ERROR: {label} -> {type(e).__name__}: {e}")


def test_basic_write_read():
    with tempfile.TemporaryDirectory() as d:
        fk = FileToolkit(root_dir=d)
        fk.write_file("a.py", "x = 1\ny = 2\n")
        out = fk.read_file("a.py")
        assert "x = 1" in out and "y = 2" in out


def test_windowed_read():
    with tempfile.TemporaryDirectory() as d:
        fk = FileToolkit(root_dir=d)
        fk.write_file("a.py", "\n".join(f"line{i}" for i in range(1, 21)))
        out = fk.read_file("a.py", offset=5, limit=3)
        assert "line5" in out and "line7" in out and "line9" not in out


def test_edit_requires_read_first():
    with tempfile.TemporaryDirectory() as d:
        fk = FileToolkit(root_dir=d)
        Path(d, "a.py").write_text("x = 1\n")
        try:
            fk.edit_file("a.py", "x = 1", "x = 2")
            assert False, "should have raised NotReadError"
        except NotReadError:
            pass


def test_edit_rejects_ambiguous_match():
    with tempfile.TemporaryDirectory() as d:
        fk = FileToolkit(root_dir=d)
        fk.write_file("a.py", "x = 1\nx = 1\n")
        fk.read_file("a.py")
        try:
            fk.edit_file("a.py", "x = 1", "x = 2")
            assert False, "should have raised AmbiguousMatchError"
        except AmbiguousMatchError:
            pass


def test_edit_succeeds_when_unique():
    with tempfile.TemporaryDirectory() as d:
        fk = FileToolkit(root_dir=d)
        fk.write_file("a.py", "x = 1\ny = 2\n")
        fk.read_file("a.py")
        fk.edit_file("a.py", "x = 1", "x = 99")
        assert "x = 99" in Path(d, "a.py").read_text()


def test_edit_preserves_indentation():
    with tempfile.TemporaryDirectory() as d:
        fk = FileToolkit(root_dir=d)
        fk.write_file("a.py", "def f():\n    x = 1\n    return x\n")
        fk.read_file("a.py")
        fk.edit_file("a.py", "    x = 1", "    x = 1\n    x += 1")
        result = Path(d, "a.py").read_text()
        assert "    x = 1\n    x += 1\n    return x" in result


def test_stale_read_detected():
    with tempfile.TemporaryDirectory() as d:
        fk = FileToolkit(root_dir=d)
        fk.write_file("a.py", "x = 1\n")
        fk.read_file("a.py")
        # simulate a concurrent writer changing the file after our read
        Path(d, "a.py").write_text("x = 999\n")
        try:
            fk.edit_file("a.py", "x = 1", "x = 2")
            assert False, "should have raised StaleReadError"
        except StaleReadError:
            pass


def test_multi_edit_atomic_failure_writes_nothing():
    with tempfile.TemporaryDirectory() as d:
        fk = FileToolkit(root_dir=d)
        fk.write_file("a.py", "x = 1\ny = 2\n")
        fk.read_file("a.py")
        try:
            fk.multi_edit("a.py", {"x = 1": "x = 9", "z = 999": "z = 1"})
            assert False, "should have raised NoMatchError"
        except NoMatchError:
            pass
        # first edit must NOT have been applied since the batch failed
        content = Path(d, "a.py").read_text()
        assert "x = 1" in content and "x = 9" not in content


def test_multi_edit_success():
    with tempfile.TemporaryDirectory() as d:
        fk = FileToolkit(root_dir=d)
        fk.write_file("a.py", "x = 1\ny = 2\n")
        fk.read_file("a.py")
        fk.multi_edit("a.py", {"x = 1": "x = 9", "y = 2": "y = 8"})
        content = Path(d, "a.py").read_text()
        assert "x = 9" in content and "y = 8" in content


def test_path_escape_blocked():
    with tempfile.TemporaryDirectory() as d:
        fk = FileToolkit(root_dir=d)
        try:
            fk.read_file("../../etc/passwd")
            assert False, "should have raised PathEscapeError"
        except PathEscapeError:
            pass


def test_delete_file():
    with tempfile.TemporaryDirectory() as d:
        fk = FileToolkit(root_dir=d)
        fk.write_file("a.py", "x = 1\n")
        fk.delete_file("a.py")
        assert not Path(d, "a.py").exists()

def test_delete_multiple_files():
    with tempfile.TemporaryDirectory() as d:
        fk = FileToolkit(root_dir=d)
        fk.write_file("a.py", "x = 1\n")
        fk.write_file("b.py", "y = 2\n")
        fk.delete_file(["a.py", "b.py"])
        assert not Path(d, "a.py").exists()
        assert not Path(d, "b.py").exists()


def test_grep_finds_and_reports_line():
    with tempfile.TemporaryDirectory() as d:
        fk = FileToolkit(root_dir=d)
        fk.write_file("a.py", "def foo():\n    pass\n")
        fk.write_file("b.py", "from a import foo\nfoo()\n")
        out = fk.grep("foo")
        assert "a.py:1" in out and "b.py:1" in out and "b.py:2" in out


def test_grep_respects_root_dir_scope():
    with tempfile.TemporaryDirectory() as d:
        fk = FileToolkit(root_dir=d)
        try:
            fk.grep("foo", path="../../etc")
            assert False, "should have raised PathEscapeError"
        except PathEscapeError:
            pass


def test_trim_short_text_unchanged():
    from src.agents.tools.file_ops import _trim
    assert _trim("short") == "short"


def test_trim_long_text_truncates_middle():
    from src.agents.tools.file_ops import _trim
    long_text = "A" * 3000 + "B" * 3000
    out = _trim(long_text, limit=100)
    assert len(out) < len(long_text)
    assert out.startswith("A")
    assert out.endswith("B")
    assert "truncated" in out


def test_bash_selective_hash_invalidation_preserves_unchanged_and_clears_changed():
    import subprocess as sp
    from src.agents.tools import file_ops as fo

    with tempfile.TemporaryDirectory() as d:
        fk = FileToolkit(root_dir=d)
        fk.write_file("unchanged.py", "a = 1\n")
        fk.write_file("modified.py", "b = 1\n")
        fk.write_file("deleted.py", "c = 1\n")

        fk.read_file("unchanged.py")
        fk.read_file("modified.py")
        fk.read_file("deleted.py")
        assert len(fk._read_hashes) == 3

        original_run = fo.subprocess.run

        def fake_run(*args, **kwargs):
            # simulate bash modifying modified.py and deleting deleted.py on disk
            (Path(d) / "modified.py").write_text("b = 2\n")
            (Path(d) / "deleted.py").unlink()
            class FakeResult:
                returncode = 0
                stdout = "done"
                stderr = ""
            return FakeResult()

        fo.subprocess.run = fake_run
        try:
            fk.bash("some_cmd")
        finally:
            fo.subprocess.run = original_run

        # unchanged.py hash is preserved, modified.py and deleted.py are invalidated
        assert str((Path(d) / "unchanged.py").resolve()) in fk._read_hashes
        assert str((Path(d) / "modified.py").resolve()) not in fk._read_hashes
        assert str((Path(d) / "deleted.py").resolve()) not in fk._read_hashes
        assert len(fk._read_hashes) == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            check(name, fn)