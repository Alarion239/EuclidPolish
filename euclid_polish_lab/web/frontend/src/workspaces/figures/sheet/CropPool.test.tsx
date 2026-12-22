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
      // the lens has to be on, else a click only pans and S refuses
      expect(screen.getByText(/press L for the lens, click the image to freeze a region, then press S/)).toBeTruthy();
      fireEvent.click(screen.getByRole("button", { name: button }));
      expect(screen.getByTestId("where").textContent).toBe(path);
    });
});

describe("a crop pool whose list did not load", () => {
  it("does not say that there are no crops", () => {
    render(
      <MemoryRouter>
        <CropPool pool={[]} loading={false} unknown regime="real" view="table" onView={nothing} find="" onFind={nothing}
          columns={[]} onColumns={nothing} onToggle={nothing} rows={[]} onOpen={nothing} onRename={nothing}
          onDeleteTicked={nothing} capped={false} />
      </MemoryRouter>,
    );
    expect(screen.queryByText(/No real saved crops/)).toBeNull();
    expect(screen.queryByRole("button", { name: "Open Sky › Targets" })).toBeNull();
    expect(screen.getByText("The saved crops are not known until the list loads.")).toBeTruthy();
  });
});
