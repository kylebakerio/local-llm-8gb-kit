/** @jsxImportSource @opentui/solid */
// opencode-task-driver's sidebar 0.1.0 -- built from src/tui-core.js + src/driver-tui.tsx (source sha256 4a6b78b6f11b81a8). Do not edit; run `npm run build`.
// The sidebar of opencode's TUI: the driver's task list. A TUI plugin, loaded from tui.json (not opencode.json); it only
// reads the driver's state file, so it changes nothing the model sees, and `opencode run` never loads it.
import { createMemo, createSignal, Index, onCleanup, Show } from "solid-js";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
const core = (() => {
// The sidebar (src/driver-tui.tsx): what it shows, worked out from the driver's state file and opencode's todo list.
// Pure functions, no imports (scripts/build.mjs inlines this file into dist/driver-tui.tsx, as core.js into the driver).

const TUI_VERSION = "0.1.0";
const TUI_ID = "task-driver-sidebar";
const BUILTIN_TODO = "internal:sidebar-todo";   // opencode's own Todo panel (tui.json's plugin_enabled can hide it)
const POLL_MS = 1000;
const CLIP = 120;                                      // characters of a title or a step (the sidebar is about 37 columns wide)
const TASK_MARK = { given_up: "x", unfinished: "-" };
const STEP_MARK = { completed: "✓", in_progress: "•", cancelled: "-" };

// Where the driver keeps its per-session state: the same rule as src/plugin.js (its `dir` option, else
// $XDG_DATA_HOME/opencode/task-driver, else ~/.local/share/opencode/task-driver). A driver with a `dir` option needs the
// same `dir` here. join = path.join.
function stateDir(options, env, home, join) {
  const dir = options && options.dir;
  return String(dir || join((env && env.XDG_DATA_HOME) || join(home, ".local", "share"), "opencode", "task-driver"));
}

function stateName(sessionID) {
  return String(sessionID).replace(/[^A-Za-z0-9_-]/g, "_") + ".json";
}

// one line, no control characters (a title is text the model wrote), clipped
function line(text) {
  const s = String(text == null ? "" : text).replace(/[\u0000-\u001f\u007f-\u009f]+/g, " ").replace(/\s+/g, " ").trim();
  const c = [...s];
  return c.length > CLIP ? c.slice(0, CLIP - 1).join("").trimEnd() + "…" : s;
}

const isObj = (x) => !!x && typeof x === "object" && !Array.isArray(x);
const list = (x) => (Array.isArray(x) ? x : []);
const steps = (x) => list(x).filter(isObj).map((s) => ({ content: line(s.content), status: String(s.status || "") })).filter((s) => s.content);

// The state file's text -> {tasks: [{title, status, implicit, tracked, steps}]}, or null (not a state file: broken JSON,
// another shape, no task array). tracked: the driver keeps this task's step list (its stepLists option).
function parseState(text) {
  let s;
  try { s = JSON.parse(text); } catch { return null; }
  if (!isObj(s) || !Array.isArray(s.tasks)) return null;
  return {
    tasks: s.tasks.filter(isObj).map((t) => ({
      title: line(t.title) || `Task ${t.id == null ? "" : t.id}`.trim(),
      status: String(t.status || ""),
      implicit: t.implicit === true,
      tracked: t.steps !== undefined,
      steps: steps(t.steps),
    })),
  };
}

// {depth, mark, text, tone}; tone: "current" | "failed" | "muted"
const stepItem = (s, depth) => ({ depth, mark: STEP_MARK[s.status] || " ", text: s.content, tone: s.status === "in_progress" ? "current" : "muted" });
const sameSteps = (a, b) => a.length === b.length && a.every((x, i) => x.content === b[i].content && x.status === b[i].status);

// A request the model works without filing a list stays open in the driver until the next message; once its whole step
// list is done, it reads as done here.
const requestDone = (t) => t.implicit && t.steps.some((s) => s.status === "completed") && t.steps.every((s) => s.status === "completed" || s.status === "cancelled");

// The driver's tasks, the current one with its steps: {title, items}, or null when there is nothing to show (no tasks; or
// one request that is not a filed list and has no steps yet: its title would only repeat the message).
function taskSection(state) {
  const tasks = state ? state.tasks : [];
  if (!tasks.length || (tasks.length === 1 && tasks[0].implicit && !tasks[0].steps.length)) return null;
  const cur = tasks.findIndex((t) => t.status === "open");
  const items = [];
  let finished = 0;
  tasks.forEach((t, i) => {
    const done = t.status === "done" || (i === cur && requestDone(t)), current = i === cur && !done;
    items.push({ depth: 0, mark: current ? "•" : done ? "✓" : TASK_MARK[t.status] || " ", text: t.title,
                 tone: current ? "current" : t.status === "given_up" ? "failed" : "muted" });
    if (i === cur) items.push(...t.steps.map((s) => stepItem(s, 1)));
    if (done) finished += 1;
  });
  return { title: tasks.length > 1 ? `Tasks ${finished}/${tasks.length}` : "Task", items };
}

// opencode's own todo list where the driver's tasks do not already show it, so that hiding opencode's Todo panel loses
// nothing: a session without driver state (the driver off, another machine's server), a driver that keeps no step
// lists, a list written after the last task closed. As in opencode's panel, a list with every item completed is not shown.
function todoSection(state, rawTodos) {
  const todos = steps(rawTodos);
  if (!todos.some((t) => t.status !== "completed")) return null;
  const tasks = state ? state.tasks : [];
  const cur = tasks.find((t) => t.status === "open");
  if (cur ? cur.tracked : tasks.some((t) => sameSteps(t.steps, todos))) return null;
  return { title: "Todo", items: todos.map((s) => stepItem(s, 0)) };
}

// is opencode's own Todo panel on? (api.plugins.list())
function builtinTodoOn(plugins) {
  return list(plugins).some((p) => isObj(p) && p.id === BUILTIN_TODO && p.active === true);
}

// (sessionID) -> the parsed state or null, read again only when the file changed (the driver saves by writing a new file
// and renaming it over the old one). fs, join: node's.
function stateReader(fs, dir, join) {
  let last = { name: null, key: null, state: null };
  return (sessionID) => {
    const name = stateName(sessionID);
    try {
      const f = join(dir, name);
      const st = fs.statSync(f);
      const key = `${st.ino}:${st.mtimeMs}:${st.size}`;
      if (last.name !== name || last.key !== key) last = { name, key, state: parseState(fs.readFileSync(f, "utf8")) };
    } catch { last = { name, key: null, state: null }; }
    return last.state;
  };
}
return { TUI_VERSION, TUI_ID, BUILTIN_TODO, POLL_MS, stateDir, stateName, line, parseState, taskSection, todoSection, builtinTodoOn, stateReader };
})();

function Section(props) {
  const [open, setOpen] = createSignal(true);
  const theme = () => props.api.theme.current;
  const items = () => (props.section ? props.section.items : []);
  const folds = () => items().length > 2;
  const color = (tone) => (tone === "current" ? theme().warning : tone === "failed" ? theme().error : theme().textMuted);
  return (
    <Show when={items().length > 0}>
      <box>
        <box flexDirection="row" gap={1} onMouseDown={() => folds() && setOpen((x) => !x)}>
          <Show when={folds()}><text fg={theme().text}>{open() ? "▼" : "▶"}</text></Show>
          <text fg={theme().text}><b>{props.section ? props.section.title : ""}</b></text>
        </box>
        <Show when={!folds() || open()}>
          <Index each={items()}>{(it) => (
            <box flexDirection="row" paddingLeft={it().depth * 4}>
              <text flexShrink={0} fg={color(it().tone)}>{`[${it().mark}] `}</text>
              <text flexGrow={1} wrapMode="word" fg={color(it().tone)}>{it().text}</text>
            </box>
          )}</Index>
        </Show>
      </box>
    </Show>
  );
}

function Sidebar(props) {
  const read = core.stateReader(fs, props.dir, path.join);
  const [tick, setTick] = createSignal(0);
  const timer = setInterval(() => setTick((n) => n + 1), core.POLL_MS);
  onCleanup(() => clearInterval(timer));
  const state = createMemo(() => { tick(); return read(props.session_id); });
  const builtin = createMemo(() => { tick(); return core.builtinTodoOn(props.api.plugins.list()); });
  const tasks = createMemo(() => core.taskSection(state()));
  const todo = createMemo(() => (builtin() ? null : core.todoSection(state(), props.api.state.session.todo(props.session_id))));
  return (
    <Show when={tasks() || todo()}>
      <box gap={1}>
        <Section api={props.api} section={tasks()} />
        <Section api={props.api} section={todo()} />
      </box>
    </Show>
  );
}

const tui = async (api, options) => {
  const dir = core.stateDir(options, process.env, os.homedir(), path.join);
  api.slots.register({
    order: 400,   // where opencode's Todo panel is
    slots: { sidebar_content(_ctx, props) { return <Sidebar api={api} dir={dir} session_id={props.session_id} />; } },
  });
};

export default { id: core.TUI_ID, tui };
