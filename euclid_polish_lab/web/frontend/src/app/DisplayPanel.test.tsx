import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { useDisplay } from "../state/display";
import { DisplaySettingsForm } from "./DisplayPanel";

afterEach(() => { cleanup(); useDisplay.getState().reset(); });

describe("surface brightness in the Display panel", () => {
  it("says it is on for real sky only until the user chooses, not that it is on", () => {
    render(<DisplaySettingsForm />);
    const real = screen.getByRole("radio", { name: /On for real sky/ });
    expect(real.getAttribute("aria-checked")).toBe("true");
    fireEvent.click(screen.getByRole("radio", { name: "Always" }));
    expect(useDisplay.getState().matchSurfaceBrightness).toBe(true);
    fireEvent.click(screen.getByRole("radio", { name: "Off" }));
    expect(useDisplay.getState().matchSurfaceBrightness).toBe(false);
    fireEvent.click(screen.getByRole("radio", { name: "On for real sky" }));
    expect(useDisplay.getState().matchSurfaceBrightness).toBeNull();
  });
});
