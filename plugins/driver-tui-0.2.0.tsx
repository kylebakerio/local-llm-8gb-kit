/** @jsxImportSource @opentui/solid */
// opencode-task-driver's sidebar 0.2.0 -- built from src/tui-core.js + src/driver-tui.tsx (source sha256 904809b5ee4f91cf). Do not edit; run `npm run build`.
// The sidebar of opencode's TUI: the driver's task list, and a task's details in a dialog (click one, or /tasks). A TUI
// plugin, loaded from tui.json (not opencode.json); it only reads the driver's state file, so it changes nothing the model
// sees, and `opencode run` never loads it.
import { createMemo, createSignal, Index, onCleanup, onMount, Show } from "solid-js";
import { useTerminalDimensions } from "@opentui/solid";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
const core = (() => {
// The sidebar (src/driver-tui.tsx): what it shows, worked out from the driver's state file and opencode's todo list.
// Pure functions, no imports (scripts/build.mjs inlines this file into dist/driver-tui.tsx, as core.js into the driver).

const TUI_VERSION = "0.2.0";
const TUI_ID = "task-driver-sidebar";
const BUILTIN_TODO = "internal:sidebar-todo";   // opencode's own Todo panel (tui.json's plugin_enabled can hide it)
const POLL_MS = 1000;
const CLIP = 120;                                      // characters of a title or a step (the sidebar is about 37 columns wide)
const BRIEF = 60;                                      // characters of a task's line under "more"
const LONG = 60000;                                    // characters of one text in a task's details (the driver keeps at most 64,000)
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
function line(text, max = CLIP) {
  const s = String(text == null ? "" : text).replace(/[\u0000-\u001f\u007f-\u009f]+/g, " ").replace(/\s+/g, " ").trim();
  const c = [...s];
  return c.length > max ? c.slice(0, max - 1).join("").trimEnd() + "…" : s;
}

// a text as written, its lines kept: no other control characters (escape sequences whole), tabs as two spaces
function block(text) {
  if (typeof text !== "string") return "";
  const s = text.replace(/\r\n?/g, "\n").replace(/\u001b(?:\[[0-9;?]*[ -/]*[@-~])?/g, "").replace(/\t/g, "  ")
    .replace(/[\u0000-\u0009\u000b-\u001f\u007f-\u009f]+/g, "").replace(/[ ]+$/gm, "").replace(/\n{3,}/g, "\n\n").replace(/^\n+|\n+$/g, "");
  return s.length > LONG ? s.slice(0, LONG) + "\n…" : s;
}

const isObj = (x) => !!x && typeof x === "object" && !Array.isArray(x);
const list = (x) => (Array.isArray(x) ? x : []);
const steps = (x) => list(x).filter(isObj).map((s) => ({ content: line(s.content), status: String(s.status || "") })).filter((s) => s.content);

// The state file's text -> {tasks: [{id, title, status, implicit, tracked, steps, raw}]}, or null (not a state file: broken
// JSON, another shape, no task array). tracked: the driver keeps this task's step list (its stepLists option); raw: the
// task as saved (its details).
function parseState(text) {
  let s;
  try { s = JSON.parse(text); } catch { return null; }
  if (!isObj(s) || !Array.isArray(s.tasks)) return null;
  return {
    tasks: s.tasks.filter(isObj).map((t, i) => ({
      id: Number.isInteger(t.id) ? t.id : i + 1,
      title: line(t.title) || `Task ${t.id == null ? "" : t.id}`.trim(),
      status: String(t.status || ""),
      implicit: t.implicit === true,
      tracked: t.steps !== undefined,
      steps: steps(t.steps),
      raw: t,
    })),
  };
}

// {depth, mark, text, tone, task}; tone: "current" | "failed" | "muted"; task: the id of the task it belongs to (a click
// opens its details), none for the plain todo list; no mark: a line of text
const stepItem = (s, depth) => ({ depth, mark: STEP_MARK[s.status] || " ", text: s.content, tone: s.status === "in_progress" ? "current" : "muted" });
const sameSteps = (a, b) => a.length === b.length && a.every((x, i) => x.content === b[i].content && x.status === b[i].status);

// A request the model works without filing a list stays open in the driver until the next message; once its whole step
// list is done, it reads as done here.
const requestDone = (t) => t.implicit && t.steps.some((s) => s.status === "completed") && t.steps.every((s) => s.status === "completed" || s.status === "cancelled");

// the start of a task's text, for "more": without the title it may begin with (a request's title is its first line)
function brief(t) {
  const title = t.title.replace(/(?:…|\.\.\.)$/, ""), d = line(t.raw && t.raw.details, 400);
  return line(d.startsWith(title) ? d.slice(title.length).replace(/^[\s.:;,-]+/, "") : d, BRIEF);
}

const current = (tasks) => tasks.findIndex((t) => t.status === "open");
const isDone = (t, cur) => t.status === "done" || (cur && requestDone(t));
const taskMark = (t, cur) => (isDone(t, cur) ? "✓" : cur ? "•" : TASK_MARK[t.status] || " ");

// The driver's tasks, the current one with its steps: {title, items}, or null when there is nothing to show (no tasks; or
// one request that is not a filed list and has no steps yet: its title would only repeat the message). more: a line of
// each task's text under it.
function taskSection(state, { more = false } = {}) {
  const tasks = state ? state.tasks : [];
  if (!tasks.length || (tasks.length === 1 && tasks[0].implicit && !tasks[0].steps.length)) return null;
  const at = current(tasks), items = [];
  let finished = 0;
  tasks.forEach((t, i) => {
    const cur = i === at, done = isDone(t, cur);
    items.push({ depth: 0, mark: taskMark(t, cur), text: t.title, task: t.id,
                 tone: cur && !done ? "current" : t.status === "given_up" ? "failed" : "muted" });
    const b = more ? brief(t) : "";
    if (b) items.push({ depth: 1, text: b, tone: "muted", task: t.id });
    if (cur) items.push(...t.steps.map((x) => ({ ...stepItem(x, 1), task: t.id })));
    if (done) finished += 1;
  });
  return { title: tasks.length > 1 ? `Tasks ${finished}/${tasks.length}` : "Task", items };
}

// every task, for a menu: [{id, title, note}] and the current one's id
function taskMenu(state) {
  const tasks = state ? state.tasks : [], at = current(tasks);
  return { options: tasks.map((t, i) => ({ id: t.id, title: `[${taskMark(t, i === at)}] ${t.title}` })),
           current: at >= 0 ? tasks[at].id : tasks.length ? tasks[tasks.length - 1].id : null };
}

const STATUS = { done: "done", given_up: "given up", unfinished: "set aside unfinished" };
const strings = (x) => list(x).filter((v) => typeof v === "string").map((v) => line(v, 400)).filter(Boolean);

// One task in full: {title, status, sections: [{heading, text} | {heading, steps} | {heading, lines}], prev, next} (prev,
// next: the ids of the tasks beside it, or null), or null when the state has no such task.
function taskDetails(state, id) {
  const tasks = state ? state.tasks : [], i = tasks.findIndex((t) => t.id === id);
  if (i < 0) return null;
  const t = tasks[i], r = t.raw, at = current(tasks), cur = i === at;
  const sections = [];
  const text = (heading, v) => { const b = block(v); if (b) sections.push({ heading, text: b }); };
  text(t.implicit ? "Your message" : "What to do", r.details);
  const st = list(r.steps).filter(isObj).map((x) => ({ mark: STEP_MARK[x.status] || " ", text: line(x.content, 600), tone: cur && x.status === "in_progress" ? "current" : "muted" })).filter((x) => x.text);
  if (st.length) sections.push({ heading: "Steps", steps: st });
  text("Notes from a first look (not verified)", r.planner_notes);
  const notes = list(r.notes).map((n) => block(isObj(n) ? n.text : n)).filter(Boolean);
  if (notes.length) sections.push({ heading: notes.length > 1 ? `Progress notes (${notes.length})` : "Progress note", text: notes.map((n) => "- " + n.split("\n").join("\n  ")).join("\n") });
  text("Handed on to the tasks after it", r.handoff);
  text("Report", r.report);
  text("Summary", r.summary);
  text("Why it was given up", r.reason);
  for (const [heading, v] of [["Files changed", r.changed], ["Files read", r.reads]]) {
    const files = strings(v);
    if (files.length) sections.push({ heading: `${heading} (${files.length})`, lines: files });
  }
  const status = t.status === "open" ? (cur ? (isDone(t, true) ? "every step done" : "current") : "later")
    : t.status === "done" && r.closed_by === "next-request" ? "closed by your next message" : STATUS[t.status] || t.status || "?";
  return { title: line(t.implicit ? t.title : r.title, 400) || t.title, status: `${tasks.length > 1 ? `Task ${i + 1} of ${tasks.length}` : "Task"}: ${status}`, sections,
           prev: i > 0 ? tasks[i - 1].id : null, next: i + 1 < tasks.length ? tasks[i + 1].id : null };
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
return { TUI_VERSION, TUI_ID, BUILTIN_TODO, POLL_MS, stateDir, stateName, line, block, parseState, brief, taskSection, taskMenu, taskDetails, todoSection, builtinTodoOn, stateReader };
})();

const color = (theme, tone) => (tone === "current" ? theme.warning : tone === "failed" ? theme.error : theme.textMuted);

// a signal that moves once per poll while its component is on screen
function useTick() {
  const [tick, setTick] = createSignal(0);
  const timer = setInterval(() => setTick((n) => n + 1), core.POLL_MS);
  onCleanup(() => clearInterval(timer));
  return tick;
}

function Item(props) {
  const [hover, setHover] = createSignal(false);
  const theme = () => props.api.theme.current;
  const opens = () => props.item.task !== undefined;
  const fg = () => (hover() && opens() ? theme().text : color(theme(), props.item.tone));
  const click = () => { if (opens() && !props.api.renderer.getSelection()?.getSelectedText()) props.open(props.item.task); };   // not at the end of a drag that selected text
  return (
    <box flexDirection="row" paddingLeft={props.item.depth * 4} onMouseOver={() => setHover(true)} onMouseOut={() => setHover(false)} onMouseUp={click}>
      <Show when={props.item.mark !== undefined}><text flexShrink={0} fg={fg()}>{`[${props.item.mark}] `}</text></Show>
      <text flexGrow={1} wrapMode="word" fg={fg()}>{props.item.text}</text>
    </box>
  );
}

function Section(props) {
  const [open, setOpen] = createSignal(true);
  const theme = () => props.api.theme.current;
  const items = () => (props.section ? props.section.items : []);
  const folds = () => items().length > 2;
  return (
    <Show when={items().length > 0}>
      <box>
        <box flexDirection="row" gap={1}>
          <box flexDirection="row" gap={1} onMouseDown={() => folds() && setOpen((x) => !x)}>
            <Show when={folds()}><text fg={theme().text}>{open() ? "▼" : "▶"}</text></Show>
            <text fg={theme().text}><b>{props.section ? props.section.title : ""}</b></text>
          </box>
          <Show when={props.setMore && (!folds() || open())}>
            <text fg={theme().textMuted} onMouseUp={() => props.setMore((x) => !x)}>{props.more ? "· less" : "· more"}</text>
          </Show>
        </box>
        <Show when={!folds() || open()}>
          <Index each={items()}>{(it) => <Item api={props.api} item={it()} open={props.open} />}</Index>
          <Show when={props.setMore && props.more}><text fg={theme().textMuted}>(click a task to read all of it)</text></Show>
        </Show>
      </box>
    </Show>
  );
}

// One task in full, in a dialog; it follows the state file while it is open. left / right: the task before / after.
function Details(props) {
  const size = useTerminalDimensions();
  const tick = useTick();
  const [id, setId] = createSignal(props.id);
  const theme = () => props.api.theme.current;
  const state = createMemo(() => { tick(); return props.read(props.session_id); });      // the same object until the file changes
  const task = createMemo(() => core.taskDetails(state(), id()));
  const room = () => Math.max(4, Math.floor(size().height * 0.75) - 7);      // the dialog starts a quarter of the way down
  let scroll;
  const go = (to) => { if (to == null) return; setId(to); scroll?.scrollTo(0); };
  const by = (n) => scroll?.scrollBy(n);
  const page = () => Math.max(1, (scroll?.height ?? room()) - 2);
  onMount(() => {
    let off;
    try { off = props.api.keymap.registerLayer({
      priority: 100,
      bindings: [
        { key: "up", cmd: () => by(-1) }, { key: "down", cmd: () => by(1) },
        { key: "pageup", cmd: () => by(-page()) }, { key: "pagedown", cmd: () => by(page()) }, { key: "space", cmd: () => by(page()) },
        { key: "home", cmd: () => scroll?.scrollTo(0) }, { key: "end", cmd: () => scroll?.scrollTo(scroll.scrollHeight) },
        { key: "left", cmd: () => go(task()?.prev) }, { key: "right", cmd: () => go(task()?.next) },
      ],
    }); } catch {}   // another opencode's keymap: the mouse wheel still scrolls
    onCleanup(() => off?.());
  });
  return (
    <box paddingLeft={3} paddingRight={2} paddingBottom={1} gap={1}>
      <box flexDirection="row" justifyContent="space-between" gap={2}>
        <box flexGrow={1}>
          <text fg={theme().text} wrapMode="word"><b>{task() ? task().title : "This task is not there any more"}</b></text>
          <text fg={theme().textMuted}>{task() ? task().status : ""}</text>
        </box>
        <text flexShrink={0} fg={theme().textMuted} onMouseUp={() => props.api.ui.dialog.clear()}>esc</text>
      </box>
      <scrollbox ref={(r) => (scroll = r)} maxHeight={room()}>
        <box flexShrink={0} gap={1} paddingRight={2}>
          <Index each={task() ? task().sections : []}>{(sec) => (
            <box flexShrink={0}>
              <text fg={theme().accent}><b>{sec().heading}</b></text>
              <Show when={sec().text !== undefined}><text fg={theme().text} wrapMode="word">{sec().text}</text></Show>
              <Index each={sec().steps ?? []}>{(st) => (
                <box flexDirection="row">
                  <text flexShrink={0} fg={color(theme(), st().tone)}>{`[${st().mark}] `}</text>
                  <text flexGrow={1} wrapMode="word" fg={color(theme(), st().tone)}>{st().text}</text>
                </box>
              )}</Index>
              <Index each={sec().lines ?? []}>{(l) => <text fg={theme().textMuted} wrapMode="char">{l()}</text>}</Index>
            </box>
          )}</Index>
          <Show when={task() && !task().sections.length}><text fg={theme().textMuted}>Nothing is recorded for it.</text></Show>
        </box>
      </scrollbox>
      <text fg={theme().textMuted}>{"↑↓ PgUp PgDn scroll" + (task() && (task().prev != null || task().next != null) ? "  ←→ other tasks" : "") + "  esc close"}</text>
    </box>
  );
}

function Sidebar(props) {
  const tick = useTick();
  const state = createMemo(() => { tick(); return props.read(props.session_id); });
  const builtin = createMemo(() => { tick(); return core.builtinTodoOn(props.api.plugins.list()); });
  const tasks = createMemo(() => core.taskSection(state(), { more: props.more() }));
  const todo = createMemo(() => (builtin() ? null : core.todoSection(state(), props.api.state.session.todo(props.session_id))));
  return (
    <Show when={tasks() || todo()}>
      <box gap={1}>
        <Section api={props.api} section={tasks()} open={(id) => props.open(props.session_id, id)} more={props.more()} setMore={props.setMore} />
        <Section api={props.api} section={todo()} />
      </box>
    </Show>
  );
}

const tui = async (api, options) => {
  const dir = core.stateDir(options, process.env, os.homedir(), path.join);
  const reader = () => core.stateReader(fs, dir, path.join);
  const sidebarRead = reader();
  const [more, setMore] = createSignal(false);           // kept while the TUI runs, across sessions
  const open = (sid, id) => {
    const read = reader();
    if (api.renderer.getSelection()) api.renderer.clearSelection();      // the click itself began an (empty) one; with it, opencode's dialog ignores the first click outside
    api.ui.dialog.replace(() => <Details api={api} read={read} session_id={sid} id={id} />);
    api.ui.dialog.setSize("xlarge");
  };
  const menu = () => {
    const at = api.route.current;
    const sid = at.name === "session" && at.params ? at.params.sessionID : undefined;
    const m = core.taskMenu(sid ? reader()(sid) : null);
    if (!m.options.length) { api.ui.dialog.clear(); api.ui.toast({ message: "The task driver has no tasks in this session." }); return; }
    if (m.options.length === 1) { open(sid, m.options[0].id); return; }
    const Select = api.ui.DialogSelect;
    api.ui.dialog.replace(() => <Select title="Tasks" current={m.current} options={m.options.map((o) => ({ title: o.title, value: o.id }))} onSelect={(o) => open(sid, o.value)} />);
    api.ui.dialog.setSize("large");
  };
  api.slots.register({
    order: 400,   // where opencode's Todo panel is
    slots: { sidebar_content(_ctx, props) { return <Sidebar api={api} read={sidebarRead} session_id={props.session_id} open={open} more={more} setMore={setMore} />; } },
  });
  try {
    api.keymap.registerLayer({ commands: [{ name: "task-driver.tasks", title: "Task details", slashName: "tasks", category: "Session", namespace: "palette", run: menu }] });
  } catch {}   // another opencode's keymap: the sidebar without /tasks
};

export default { id: core.TUI_ID, tui };
