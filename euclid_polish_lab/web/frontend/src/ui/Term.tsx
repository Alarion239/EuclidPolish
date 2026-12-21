/* A word of the console, explained where it stands:
 *
 *   <Term id="knee" />                      "Knee"
 *   <Term id="tier">BHR</Term>              the page's own word
 *
 * A dotted underline; the definition (app/glossary.ts) shows in the kit
 * Tooltip on hover, on keyboard focus and on a tap. Do not put it inside a
 * link or a button. */
import { useState, type ReactNode } from "react";
import { glossaryEntry, type GlossaryId } from "../app/glossary";
import { Tooltip } from "./overlays";
import "./term.css";

export function Term({ id, children }: { id: GlossaryId; children?: ReactNode }) {
  const word = glossaryEntry(id);
  const [open, setOpen] = useState(false);
  return (
    <Tooltip open={open} onOpenChange={setOpen}
      content={<span className="ui-term__tip"><strong>{word.term}</strong> {word.text}</span>}>
      <span className="ui-term" tabIndex={0}
        // Radix closes a tooltip on press; a tap (no hover) opens it instead.
        onPointerDown={(e) => e.preventDefault()}
        onClick={(e) => { e.preventDefault(); setOpen(true); }}>
        {children ?? word.term}
      </span>
    </Tooltip>
  );
}
