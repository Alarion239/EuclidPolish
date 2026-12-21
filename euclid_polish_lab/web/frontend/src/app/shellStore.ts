/* Open/closed state of the shell's overlays (palette, ? sheet, display
 * panel, job tray, narrow-screen rail drawer), so any part of the app — a
 * shortcut, a palette command, a page button — can open one. Session-only. */
import { create } from "zustand";
import type { GlossaryId } from "./glossary";

export type ShellOverlay = "palette" | "shortcuts" | "display" | "tray" | "drawer";

type ShellUi = Record<ShellOverlay, boolean> & {
  /** The glossary word the ? sheet opens at (null: its top). */
  word: GlossaryId | null;
  openWord: (word: GlossaryId) => void;
  setOpen: (overlay: ShellOverlay, open: boolean) => void;
  toggle: (overlay: ShellOverlay) => void;
  /** Open one overlay and close the others (they are mutually exclusive). */
  openOnly: (overlay: ShellOverlay) => void;
  closeAll: () => void;
};

const CLOSED: Record<ShellOverlay, boolean> = {
  palette: false, shortcuts: false, display: false, tray: false, drawer: false,
};

export const useShellUi = create<ShellUi>()((set, get) => ({
  ...CLOSED,
  word: null,
  openWord: (word) => set({ ...CLOSED, shortcuts: true, word }),
  setOpen: (overlay, open) => set({ [overlay]: open, ...(overlay === "shortcuts" ? { word: null } : {}) } as Partial<ShellUi>),
  toggle: (overlay) => set({ [overlay]: !get()[overlay], word: null } as Partial<ShellUi>),
  openOnly: (overlay) => set({ ...CLOSED, [overlay]: true, word: null }),
  closeAll: () => set({ ...CLOSED, word: null }),
}));

export const openPalette = () => useShellUi.getState().openOnly("palette");
export const openDisplayPanel = () => useShellUi.getState().openOnly("display");
export const openShortcutSheet = () => useShellUi.getState().openOnly("shortcuts");
