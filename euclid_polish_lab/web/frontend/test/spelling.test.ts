/* The console's visible text is American. Checked on the sources: every quoted
 * or JSX text on a line of code that reads as words (it has a space, or starts
 * with a capital). Identifiers, keys and addresses keep their spelling
 * (tests/test_console_spelling.py checks the server's text). */
import { describe, expect, it } from "vitest";

const sources = import.meta.glob(["../src/**/*.ts", "../src/**/*.tsx", "!../src/**/*.test.*", "!../src/**/testing/**",
  "!../src/**/testFixtures.ts"], { query: "?raw", import: "default", eager: true }) as Record<string, string>;

const BRITISH = /\b(catalogues?d?|coloured|colours?|centres?|centred|neighbours?|behaviour|grey|labelled|analys(?:e|ed|ing)|artefacts?)\b/i;
const TEXT = /"([^"\n]*)"|`([^`\n]*)`|>([^<>{}=;()]+)</g;

function british(line: string): string[] {
  if (/^\s*(\/\/|\/\*|\*|import )/.test(line)) return [];
  const code = line.replace(/\/\*.*?\*\//g, "");
  return [...code.matchAll(TEXT)].map((m) => (m[1] ?? m[2] ?? m[3]).replace(/\$\{[^}]*\}/g, "").trim())
    .filter((text) => BRITISH.test(text) && (text.includes(" ") || /^[A-Z]/.test(text)));
}

describe("visible text", () => {
  it("is in American spelling", () => {
    const found = Object.entries(sources).flatMap(([path, source]) => source.split("\n")
      .flatMap((line, i) => british(line).map((text) => `${path}:${i + 1}: ${text}`)));
    expect(Object.keys(sources).length).toBeGreaterThan(100);
    expect(found).toEqual([]);
  });
});
