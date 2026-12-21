/* Guard: every exported name of the source is named a second time, in its own
 * file or in another one. An export that only its definition names has no user. */
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import { expect, it } from "vitest";

const files = (dir: string): string[] => readdirSync(dir).flatMap((name) => {
  const path = join(dir, name);
  return statSync(path).isDirectory() ? files(path) : /\.tsx?$/.test(name) ? [path] : [];
});
const EXPORT = /^export (?:async )?(?:const|function|type|class|interface|enum|let) (\w+)/gm;

it("every export has a user", () => {
  const texts = files(join(__dirname, "..")).map((path) =>
    [path, readFileSync(path, "utf8").replace(/(^|\s)(\/\*[\s\S]*?\*\/|\/\/.*$)/gm, " ")] as const);
  const uses = new Map<string, number>();
  for (const [, text] of texts) for (const word of text.match(/\w+/g) ?? []) uses.set(word, (uses.get(word) ?? 0) + 1);
  const unused = texts.filter(([path]) => !/\.test\.tsx?$/.test(path)).flatMap(([path, text]) =>
    [...text.matchAll(EXPORT)].filter(([, name]) => uses.get(name) === 1).map(([, name]) => `${path}: ${name}`));
  expect(unused).toEqual([]);
});
