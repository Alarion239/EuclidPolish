import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ModelsCell } from "./ModelsCell";

describe("Lineage model cell", () => {
  it("names the models, marks production with a badge and keeps the ids in the title", () => {
    const { container } = render(<ModelsCell names={["member_279", "member_257"]} production="member_279" />);
    expect(container.textContent).toBe("EuclidPOLISH 279 production, EuclidPOLISH 257");
    expect(container.querySelector("[title]")?.getAttribute("title")).toBe("member_279, member_257");
  });

  it("draws a dash when a record names no model", () => {
    const { container } = render(<ModelsCell names={[]} production={null} />);
    expect(container.textContent).toBe("—");
  });
});
