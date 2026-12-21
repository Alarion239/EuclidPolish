import { describe, expect, it } from "vitest";
import { modelName, modelOfSpec, stepText } from "./modelName";

describe("modelName", () => {
  it("names a trained model long and short", () => {
    for (const spec of ["universal:member_279", "universal:279", "member:member_279", "member_279", "universal:279·psnr"]) {
      expect(modelName(spec), spec).toBe("EuclidPOLISH 279");
      expect(modelName(spec, "short"), spec).toBe("279");
    }
  });

  it("says the step of a milestone, and of a model when the caller knows it", () => {
    expect(modelName("milestone:member_257@200000")).toBe("EuclidPOLISH 257 at 200k steps");
    expect(modelName("milestone:member_257@200000", "short")).toBe("257 @ 200k");
    expect(modelName("milestone:member_257@15500000", "short")).toBe("257 @ 15.5M");
    expect(modelName("universal:member_279", "long", { step: 900_000 })).toBe("EuclidPOLISH 279 at 900k steps");
  });

  it("names production by the model it resolved to, never by 'production'", () => {
    expect(modelName("production", "long", { production: "universal:member_279" })).toBe("EuclidPOLISH 279");
    expect(modelName("production", "short", { production: 279 })).toBe("279");
    expect(modelName("production", "long", { production: "member_279" })).toBe("EuclidPOLISH 279");
    expect(modelName("production")).toBe("production");
    expect(modelName("production", "long", { production: "gate:x" })).toBe("production");
  });

  it("names a POLISH baseline as POLISH", () => {
    expect(modelName("universal:member_286", "long", { polish: true })).toBe("POLISH 286");
    expect(modelName("member_286", "short", { polish: true })).toBe("POLISH 286");
  });

  it("gives an unknown spec back unchanged", () => {
    for (const spec of ["mean", "rbf", "gate:p20", "universal:abc", "279", "", "milestone:member_x@1"]) {
      expect(modelName(spec), spec).toBe(spec);
      expect(modelName(spec, "short"), spec).toBe(spec);
    }
  });

  it("reads the number and step of a spec", () => {
    expect(modelOfSpec("milestone:member_257@2000000")).toEqual({ number: 257, step: 2_000_000 });
    expect(modelOfSpec("member_007")).toEqual({ number: 7, step: null });
    expect([500, 1500, 999_999, 1_000_000, 1_005_000, 15_500_000].map(stepText))
      .toEqual(["500", "1.5k", "999.999k", "1M", "1.005M", "15.5M"]);
  });
});
