import { act, fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Term } from "./Term";

describe("<Term>", () => {
  it("shows the word, or the page's own words", () => {
    render(<p><Term id="knee" /> and <Term id="tier">BHR</Term></p>);
    expect(screen.getByText("Knee").className).toBe("ui-term");
    expect(screen.getByText("BHR").tabIndex).toBe(0);
  });

  it("explains itself on keyboard focus", async () => {
    render(<Term id="holes" />);
    act(() => screen.getByText("Holes").focus());
    expect((await screen.findByRole("tooltip")).textContent).toContain("brightest 1% of LR pixels");
  });

  it("opens on a tap", async () => {
    render(<Term id="stale" />);
    const word = screen.getByText("Stale");
    fireEvent.pointerDown(word, { pointerType: "touch" });
    fireEvent.click(word);
    expect((await screen.findByRole("tooltip")).textContent).toContain("has changed since");
  });
});
