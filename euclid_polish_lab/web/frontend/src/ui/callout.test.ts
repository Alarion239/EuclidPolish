// @vitest-environment node
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

/* jsdom lays nothing out, so the rules that make a narrow callout wrap are read
 * from the stylesheet. */
const CSS = readFileSync(new URL("./ui.css", import.meta.url), "utf8");
const rule = (selector: string) => new RegExp(`(?:^|\\n)${selector.replace(/\./g, "\\.")} \\{([^}]*)\\}`).exec(CSS)?.[1] ?? "";

describe("Callout layout", () => {
  it("wraps its action below the text instead of squeezing the text", () => {
    expect(rule(".ui-callout")).toContain("flex-wrap: wrap");
    expect(rule(".ui-callout__body")).toMatch(/flex: 1 1 \d+px/);
  });
});
