import { describe, expect, it } from "vitest";
import { WORDS, glossaryEntry } from "./glossary";
import { isPagePath } from "./manifest";

describe("glossary", () => {
  it("has unique ids and terms, and links only to pages", () => {
    expect(new Set(WORDS.map((w) => w.id)).size).toBe(WORDS.length);
    expect(new Set(WORDS.map((w) => w.term)).size).toBe(WORDS.length);
    for (const w of WORDS) if (w.link) expect(isPagePath(w.link), w.id).toBe(true);
    expect(glossaryEntry("knee").term).toBe("Knee");
  });

  it("explains each word in one to three short sentences, without internal slang", () => {
    for (const w of WORDS) {
      const sentences = w.text.split(/(?<=[.!?])\s+(?=[A-Z0-9])/);
      expect(sentences.length, w.id).toBeGreaterThanOrEqual(2);
      expect(sentences.length, w.id).toBeLessThanOrEqual(3);
      expect(w.text.length, w.id).toBeLessThanOrEqual(260);
      expect(w.text, w.id).not.toMatch(/\bknobs?\b|\buniversal\b|colour/i);
    }
  });
});
