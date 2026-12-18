// Адаптер OpenCode (plugin API v2) для общих хуков агентов: scripts/agent_hooks/hooks.py (см. AGENTS.md).
// - execute.before: блокирует запрещённые shell-команды / правки (исключение превращает вызов в ошибку инструмента)
// - execute.after:  ruff fix + format изменённых Python-файлов
import { spawnSync } from "node:child_process"
import path from "node:path"

const ROOT = path.resolve(import.meta.dirname, "..", "..")
const SCRIPT = path.join(ROOT, "scripts", "agent_hooks", "hooks.py")
const ALIASES = new Map([["bash", "shell"], ["apply_patch", "patch"]])
const EDIT_TOOLS = new Set(["edit", "write", "multiedit", "patch"])

const toolName = (name) => ALIASES.get(String(name).toLowerCase()) ?? String(name).toLowerCase()

// Преобразует входные данные инструмента OpenCode в формат payload, понятный hooks.py.
function toPayload(tool, input = {}) {
  const name = toolName(tool)
  if (name === "shell") return { command: input.command ?? input.cmd, cwd: input.cwd ?? input.workdir ?? ROOT }
  if (name === "patch" && typeof input.patchText === "string") return { cwd: ROOT, tool_input: { command: input.patchText } }
  if (EDIT_TOOLS.has(name)) return { cwd: ROOT, file_path: input.filePath ?? input.path ?? input.file_path }
  return null
}

function runHook(command, payload) {
  return spawnSync("python3", [SCRIPT, command, "--agent", "opencode"], {
    cwd: ROOT,
    input: JSON.stringify(payload),
    encoding: "utf8",
    timeout: 120_000,
  })
}

export default {
  id: "ocr-utils-2.agent-hooks",
  async setup(ctx) {
    await ctx.tool.hook("execute.before", (event) => {
      const payload = toPayload(event.tool, event.input)
      if (!payload) return
      const result = runHook("guard", payload)
      if (result.status === 2) throw new Error(result.stderr.trim())
    })
    await ctx.tool.hook("execute.after", (event) => {
      if (event.status !== "completed" || !EDIT_TOOLS.has(toolName(event.tool))) return
      const payload = toPayload(event.tool, event.input)
      if (payload) runHook("format", payload)
    })
  },
}
