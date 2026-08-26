from typing import Annotated, List, Union, Optional, Tuple, Dict
from pydantic import BaseModel, Field
from src.core.config import settings

# ---- argument schemas (shown to the LLM as the tool's expected input) ----
class ReadFileArgs(BaseModel):
    path: str = Field(..., description="File path, relative to the workspace root.")
    offset: Optional[int] = Field(
        None, description="1-indexed starting line for a windowed read. Omit for a full read."
    )
    limit: Optional[int] = Field(
        None, description="Number of lines to read from offset. Omit for a full read."
    )


class WriteFileArgs(BaseModel):
    path: str = Field(..., description="File path, relative to the workspace root.")
    content: str = Field(..., description="Full file content. Overwrites if the file exists.")


class EditFileArgs(BaseModel):
    path: str = Field(..., description="File path, relative to the workspace root. Must have been read_file'd already this session.")
    old_string: str = Field(..., description="Exact text to replace, including whitespace/indentation. Must be unique in the file.")
    new_string: str = Field(..., description="Replacement text, including whatever indentation the result should have.")

# ! Potential bug: Dictionaries cannot have duplicate keys, so replacing identical snippets with different values will fail unless the LLM includes surrounding context to make the keys unique.
class MultiEditArgs(BaseModel):
    path: str = Field(..., description="File path, relative to the workspace root. Must have been read_file'd already this session.")
    edits: Dict[str, str] = Field(
        ..., description="Dictionary of edits where keys are the exact old strings to replace and values are the new replacement strings. Applied atomically. If you need to edit the exact same snippet in multiple places, include surrounding context in the key to ensure it is unique."
    )


class ListDirectoryArgs(BaseModel):
    path: str = Field(".", description="Directory path, relative to the workspace root.")


class TreeArgs(BaseModel):
    path: str = Field(".", description="Directory path, relative to the workspace root.")
    max_depth: int = Field(3, description="Maximum depth of the directory tree to display.", le=5)


class DeleteFileArgs(BaseModel):
    paths: Union[str, List[str]] = Field(..., description="File path(s) to delete, relative to the workspace root. Can be a single string or a list of strings.")


class GrepArgs(BaseModel):
    pattern: str = Field(..., description="Text (or regex, if regex=True) to search for.")
    path: str = Field(".", description="Directory or file to search under, relative to the workspace root.")
    regex: bool = Field(False, description="Treat `pattern` as a regular expression instead of a plain substring.")


class BashArgs(BaseModel):
    command: str = Field(..., description="Shell command to run. Use 'cd subdir && ...' to target a subdirectory.")
    trim_output: bool = Field(
        default=True,
        description=f"Trim the output to {settings.coding_cycle_config.max_output_chars}. Keep the default (True) unless you need the full output.",
    )
    timeout: int = Field(60, description="Max seconds before the command is killed.")


class RunCodeArgs(BaseModel):
    path: str = Field(
        ..., 
        description="Path to the executable file to run (e.g., 'script.py' or 'script.sh'). Do NOT pass raw commands. Use '.' ONLY if runner='pytest'."
    )
    runner: str = Field(
        default="python", 
        description="Interpreter or test runner to use: 'python', 'pytest', 'bash', or 'sh'."
    )
    trim_output: bool = Field(
        default=True,
        description=f"Trim the output to {settings.coding_cycle_config.max_output_chars}. Keep the default (True) unless you need the full output.",
    )
    timeout: int = Field(default=60, description="Execution timeout in seconds.", le=300)
class ExecutePythonCodeArgs(BaseModel):
    code: str = Field(
        ..., 
        description="The raw Python code string to execute."
    )
    timeout: int = Field(default=60, description="Execution timeout in seconds.", le=300)
