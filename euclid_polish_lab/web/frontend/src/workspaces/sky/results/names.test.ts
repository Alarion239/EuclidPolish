import { describe, expect, it } from "vitest";
import { cardName, currentProductionName, plainModelWords, runModelName, specName } from "./names";

describe("names of models in Sky", () => {
  it("says specs and server labels in the console's words", () => {
    expect(specName("universal:member_279")).toBe("EuclidPOLISH 279");
    expect(specName("milestone:member_257@200000", "short")).toBe("257 @ 200k");
    expect(specName("production")).toBe("production");
    expect(plainModelWords("Production · Universal 257")).toBe("EuclidPOLISH 257");
    expect(plainModelWords("production changed (universal model 257 → universal model 279)"))
      .toBe("production changed (EuclidPOLISH 257 → EuclidPOLISH 279)");
    expect(plainModelWords("universal model has no checkpoint")).toBe("model has no checkpoint");
  });

  it("names a run's production by the model it ran, with a badge beside it", () => {
    const record = { resolved: { production: { model_id: "member_257", current_production: false } } };
    expect(runModelName(record, "production")).toEqual(
      { name: "EuclidPOLISH 257", badge: "production then", text: "EuclidPOLISH 257 (production then)" });
    // a combined production has no one network: its recorded label names it
    const gate = {
      resolved: { production: { model_id: null, current_production: false } },
      model_labels: { production: "Production · spatial gate" },
    };
    expect(runModelName(gate, "production").text).toBe("spatial gate (production then)");
    expect(runModelName({}, "production")).toEqual({ name: "production", badge: null, text: "production" });
    const same = { resolved: { "universal:member_279": { model_id: "member_279", current_production: true } } };
    expect(runModelName(same, "universal:member_279").badge).toBe("production");
  });

  it("names today's production, and a tile's production SR by who made it", () => {
    expect(currentProductionName([{ kind: "production", label: "Production · Universal 279", details: { model_spec: "universal:member_279" } }]))
      .toBe("EuclidPOLISH 279");
    expect(currentProductionName([])).toBeNull();
    expect(cardName({ label: "Production · Universal 257", state: "stale" }, "production")).toBe("EuclidPOLISH 257 (production then)");
    expect(cardName({ label: "Production · Universal 279", state: "current" }, "production")).toBe("EuclidPOLISH 279 (production)");
    expect(cardName(undefined, "production")).toBe("production");
    expect(cardName({ label: "Production · Universal 257", state: "stale" }, "production", "short")).toBe("257 (production then)");
    expect(cardName(undefined, "universal:member_211", "short")).toBe("211");
  });
});
