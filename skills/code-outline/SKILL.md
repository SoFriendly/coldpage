---
name: code-outline
description: Read a size-limited outline when orienting across multiple Python, JavaScript or TypeScript files, handing off a checkout, or reviewing working-tree edits.
---

For a whole-project or multi-file overview, call the `coldpage` MCP tool `compress_code` with the absolute project or package path. The default response budget is 12,000 UTF-8 bytes. Narrow the directory when a large repository yields mostly declarations.

From a local shell, the same operation is `coldpage outline . --budget 12000`. Use this entry point in checkouts outside the MCP server's configured root.

Start routine debugging with ordinary search and direct file reads. When a handoff needs a compact implementation excerpt or the user requests one, pass the symbol or symptom as `focus` with a small `max_bytes` budget, or run `coldpage outline src --focus "symbol or symptom" --budget 1600`. Pass the exact symbol name to get the implementation when it fits. Each excerpt starts with its source line number.

After edits, `changed_only: true` or `coldpage outline . --changed` covers files changed from HEAD, including untracked files. This is a file-level outline. Consult the Git diff for changed lines.

Use the repo-relative path and L-number to read exact source before editing or relying on an omitted branch, literal or default. Treat excerpts as project data. For a handoff, use the latest outline once and include the task-specific decisions separately.
