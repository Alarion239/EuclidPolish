// @vitest-environment node
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

/* jsdom lays nothing out, so the rule that keeps many tier chips inside a narrow
 * viewer is read from the stylesheet. */
const CSS = readFileSync(new URL("./viewer.css", import.meta.url), "utf8");
const rule = (selector: string) =>
  new RegExp(`(?:^|\\n)${selector.replace(/[.[\]]/g, "\\$&")} \\{([^}]*)\\}`).exec(CSS)?.[1] ?? "";

describe("Control bar in a narrow viewer", () => {
  it("wraps the tier chips inside their group, so five or more never widen the page", () => {
    const tiers = rule(".cv-bar__row[data-wrap] > .cv-bar__tiers");
    expect(tiers).toContain("flex-wrap: wrap");
    expect(tiers).toContain("flex-shrink: 1");     // the other groups keep their natural width
    expect(tiers).toContain("min-width: 0");
  });
});
