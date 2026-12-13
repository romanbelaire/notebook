"""Claude text editor tool, aimed at notepad documents.

This is text_editor_20250728 (`str_replace_based_edit_tool`): view, create,
str_replace, and insert. There is no undo_edit. Paths are notepad ids, not
filesystem paths. `scratchpad` is the open notepad for the active graph.
`notepads` is the directory of those documents.
"""

from __future__ import annotations

from app.harness.notepad_text import (
    document_exists,
    list_documents,
    read_document_text,
    write_document_text,
)

SNIPPET_LINES = 4
COMMANDS = ("view", "create", "str_replace", "insert")
_MAX_CHARS = 16000


def run_edit(
    command: str,
    *,
    document_id: str | None,
    label: str,
    view_range: list | None = None,
    old_str: str | None = None,
    new_str: str | None = None,
    insert_line: int | None = None,
    insert_text: str | None = None,
    file_text: str | None = None,
) -> str:
    if command not in COMMANDS:
        allowed = ", ".join(COMMANDS)
        raise ValueError(
            f"Unrecognized command {command}. The allowed commands for str_replace_based_edit_tool are: {allowed}"
        )
    if label == "notepads":
        return _view_directory(command, view_range)
    if document_id is None:
        raise ValueError(f"The path {label} does not exist. Please provide a valid path.")
    if command == "create":
        if document_exists(document_id):
            raise ValueError(
                f"File already exists at: {label}. Cannot overwrite files using command `create`."
            )
        if file_text is None:
            raise ValueError("Parameter `file_text` is required for command: create")
        write_document_text(document_id, file_text.expandtabs(), title=label)
        return f"File created successfully at: {label}"
    if not document_exists(document_id):
        raise ValueError(f"The path {label} does not exist. Please provide a valid path.")
    if command == "view":
        return _view(document_id, label, view_range)
    if command == "str_replace":
        if old_str is None:
            raise ValueError("Parameter `old_str` is required for command: str_replace")
        return _str_replace(document_id, label, old_str, new_str)
    if insert_line is None:
        raise ValueError("Parameter `insert_line` is required for command: insert")
    if insert_text is None:
        raise ValueError("Parameter `insert_text` is required for command: insert")
    return _insert(document_id, label, insert_line, insert_text)


def _view_directory(command: str, view_range: list | None) -> str:
    if command != "view":
        raise ValueError(
            "The path notepads is a directory and only the `view` command can be used on directories"
        )
    if view_range:
        raise ValueError(
            "The `view_range` parameter is not allowed when `path` points to a directory."
        )
    rows = list_documents()
    body = "\n".join(f"{row['id']}\t{row['title']}" for row in rows)
    return (
        "Here's the notepad documents, excluding hidden items:\n"
        f"{body}\n"
    )


def _view(document_id: str, label: str, view_range: list | None) -> str:
    file_content = read_document_text(document_id)
    init_line = 1
    if view_range is not None:
        if len(view_range) != 2:
            raise ValueError("Invalid `view_range`. It should be a list of two integers.")
        file_lines = file_content.split("\n")
        n_lines_file = len(file_lines)
        init_line = int(view_range[0])
        final_line = int(view_range[1])
        if init_line < 1 or init_line > n_lines_file:
            raise ValueError(
                f"Invalid `view_range`: {view_range}. Its first element `{init_line}` should be within the range of lines of the file: {[1, n_lines_file]}"
            )
        if final_line > n_lines_file:
            raise ValueError(
                f"Invalid `view_range`: {view_range}. Its second element `{final_line}` should be smaller than the number of lines in the file: `{n_lines_file}`"
            )
        if final_line != -1 and final_line < init_line:
            raise ValueError(
                f"Invalid `view_range`: {view_range}. Its second element `{final_line}` should be larger or equal than its first `{init_line}`"
            )
        if final_line == -1:
            file_content = "\n".join(file_lines[init_line - 1 :])
        else:
            file_content = "\n".join(file_lines[init_line - 1 : final_line])
    return _make_output(file_content, label, init_line)


def _str_replace(document_id: str, label: str, old_str: str, new_str: str | None) -> str:
    file_content = read_document_text(document_id).expandtabs()
    old_str = old_str.expandtabs()
    new_str = new_str.expandtabs() if new_str is not None else ""
    occurrences = file_content.count(old_str)
    if occurrences == 0:
        raise ValueError(
            f"No replacement was performed, old_str `{old_str}` did not appear verbatim in {label}."
        )
    if occurrences > 1:
        file_content_lines = file_content.split("\n")
        lines = [idx + 1 for idx, line in enumerate(file_content_lines) if old_str in line]
        raise ValueError(
            f"No replacement was performed. Multiple occurrences of old_str `{old_str}` in lines {lines}. Please ensure it is unique"
        )
    new_file_content = file_content.replace(old_str, new_str)
    write_document_text(document_id, new_file_content)
    replacement_line = file_content.split(old_str)[0].count("\n")
    start_line = max(0, replacement_line - SNIPPET_LINES)
    end_line = replacement_line + SNIPPET_LINES + new_str.count("\n")
    snippet = "\n".join(new_file_content.split("\n")[start_line : end_line + 1])
    success = f"The file {label} has been edited. "
    success += _make_output(snippet, f"a snippet of {label}", start_line + 1)
    success += "Review the changes and make sure they are as expected. Edit the file again if necessary."
    return success


def _insert(document_id: str, label: str, insert_line: int, insert_text: str) -> str:
    file_text = read_document_text(document_id).expandtabs()
    insert_text = insert_text.expandtabs()
    file_text_lines = file_text.split("\n")
    n_lines_file = len(file_text_lines)
    insert_line = int(insert_line)
    if insert_line < 0 or insert_line > n_lines_file:
        raise ValueError(
            f"Invalid `insert_line` parameter: {insert_line}. It should be within the range of lines of the file: {[0, n_lines_file]}"
        )
    new_str_lines = insert_text.split("\n")
    new_file_text_lines = file_text_lines[:insert_line] + new_str_lines + file_text_lines[insert_line:]
    snippet_lines = (
        file_text_lines[max(0, insert_line - SNIPPET_LINES) : insert_line]
        + new_str_lines
        + file_text_lines[insert_line : insert_line + SNIPPET_LINES]
    )
    write_document_text(document_id, "\n".join(new_file_text_lines))
    success = f"The file {label} has been edited. "
    success += _make_output(
        "\n".join(snippet_lines),
        "a snippet of the edited file",
        max(1, insert_line - SNIPPET_LINES + 1),
    )
    success += "Review the changes and make sure they are as expected (correct indentation, no duplicate lines, etc). Edit the file again if necessary."
    return success


def _make_output(file_content: str, file_descriptor: str, init_line: int = 1) -> str:
    if len(file_content) > _MAX_CHARS:
        file_content = file_content[:_MAX_CHARS] + "\n<response clipped>"
    file_content = file_content.expandtabs()
    numbered = "\n".join(
        f"{i + init_line:6}\t{line}" for i, line in enumerate(file_content.split("\n"))
    )
    return f"Here's the result of running `cat -n` on {file_descriptor}:\n{numbered}\n"
