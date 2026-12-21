/* The "?" cheat sheet: every shortcut bound right now (global, navigation and
 * the current page's), grouped by scope, from the useShortcut registry, and
 * under them the console's words (glossary.ts). */
import { Link } from "react-router-dom";
import { comboParts, useShortcutRegistry, type ShortcutEntry } from "../hooks/useShortcut";
import { Dialog, Kbd } from "../ui";
import { WORDS, type GlossaryId } from "./glossary";
import { describePath } from "./nav";
import { useShellUi } from "./shellStore";
import "./palette.css";

function Keys({ combo }: { combo: string }) {
  const parts = comboParts(combo);
  return (
    <span className="shortcuts__keys">
      {parts.map((p, i) => (
        <span key={i}>
          {i > 0 && <span className="shortcuts__then">then</span>}
          <Kbd keys={p} />
        </span>
      ))}
    </span>
  );
}

export function groupShortcuts(entries: ShortcutEntry[]): [string, ShortcutEntry[]][] {
  const groups = new Map<string, ShortcutEntry[]>();
  const seen = new Set<string>();
  for (const e of entries) {
    if (e.hidden) continue;
    const id = `${e.scope}\u0000${e.combo}`;
    if (seen.has(id)) continue; // the same shortcut bound twice (e.g. two viewers)
    seen.add(id);
    groups.set(e.scope, [...(groups.get(e.scope) ?? []), e]);
  }
  return [...groups.entries()];
}

const rowId = (id: string) => `word-${id}`;

function Words({ at, onLeave }: { at: GlossaryId | null; onLeave: () => void }) {
  return (
    <section className="words" aria-labelledby="words-head">
      <h3 className="shortcuts__head" id="words-head">Words</h3>
      <dl>
        {WORDS.map((w) => {
          const page = w.link ? describePath(w.link) : null;
          return (
            <div key={w.id} id={rowId(w.id)} className="words__row" tabIndex={-1} data-on={w.id === at || undefined}>
              <dt>{w.term}</dt>
              <dd>
                {w.text}{" "}
                {w.link && page && (
                  <Link to={w.link} onClick={onLeave}>{[page.workspaceLabel, page.tabLabel].filter(Boolean).join(" › ")}</Link>
                )}
              </dd>
            </div>
          );
        })}
      </dl>
    </section>
  );
}

export function ShortcutSheet() {
  const open = useShellUi((s) => s.shortcuts);
  const entries = useShortcutRegistry((s) => s.entries);
  const word = useShellUi((s) => s.word);
  const setOpen = (v: boolean) => useShellUi.getState().setOpen("shortcuts", v);
  // Opened at a word (from the palette): focus it instead of the close button.
  const focusWord = (e: Event) => {
    const row = word ? document.getElementById(rowId(word)) : null;
    if (!row) return;
    e.preventDefault();
    row.focus();
    row.scrollIntoView?.({ block: "nearest" });
  };
  return (
    <Dialog open={open} onOpenChange={setOpen} title="Shortcuts and words" size="md" onOpenAutoFocus={focusWord}
      description="Shortcuts do not fire while you type in a field.">
      <div className="shortcuts">
        {groupShortcuts(entries).map(([scope, list]) => (
          <section key={scope} className="shortcuts__group">
            <h3 className="shortcuts__head">{scope}</h3>
            <dl>
              {list.map((e) => (
                <div key={e.id} className="shortcuts__row">
                  <dt>{e.description}</dt>
                  <dd><Keys combo={e.combo} /></dd>
                </div>
              ))}
            </dl>
          </section>
        ))}
      </div>
      <Words at={word} onLeave={() => setOpen(false)} />
    </Dialog>
  );
}
