import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, describe, expect, it } from "vitest";
import { CropPool } from "./CropPool";

afterEach(cleanup);

function Where() {
  return <span data-testid="where">{useLocation().pathname}</span>;
}

const nothing = () => {};

describe("an empty crop pool", () => {
  it.each([["real", "Open Sky › Targets", "/sky/targets"], ["synthetic", "Open Synthetic › Records", "/synthetic/records"]])(
    "gives the first step for %s sky and takes you there", (regime, button, path) => {
      render(
        <MemoryRouter>
          <CropPool pool={[]} loading={false} regime={regime} view="table" onView={nothing} find="" onFind={nothing}
            columns={[]} onColumns={nothing} onToggle={nothing} rows={[]} onOpen={nothing} onRename={nothing}
            onDeleteTicked={nothing} capped={false} />
          <Where />
        </MemoryRouter>,
      );
      expect(screen.getByText(/click the image to freeze a region, then press S/)).toBeTruthy();
      fireEvent.click(screen.getByRole("button", { name: button }));
      expect(screen.getByTestId("where").textContent).toBe(path);
    });
});
