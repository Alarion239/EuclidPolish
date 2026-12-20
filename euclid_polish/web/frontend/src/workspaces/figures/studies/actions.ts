/* Deleting a study (confirmed; a study with fields also loses its holylabs
 * store), shared by the list and the study views. */
import { ApiError, apiPost } from "../../../api/client";
import { invalidate } from "../../../api/query";
import { confirm, toast } from "../../../ui";
import { STUDIES_URL, studyUrl } from "./api";

/** Confirm, then delete; offline with fields asks again to delete only the local copy. */
export async function deleteStudy(study: { id: string; name: string; fields: number }): Promise<boolean> {
  const ok = await confirm({
    title: `Delete the study “${study.name}”?`,
    message: study.fields
      ? `Its numbers here and its ${study.fields} attached field${study.fields === 1 ? "" : "s"} on holylabs are deleted. This cannot be undone.`
      : "Its numbers here (and their holylabs mirror) are deleted. This cannot be undone.",
    tone: "danger", confirmLabel: "Delete",
  });
  if (!ok) return false;
  const send = (localOnly: boolean) => apiPost<{ ok: boolean; error?: string }>(`${studyUrl(study.id)}/delete`, { confirm: 1, local_only: localOnly ? 1 : null });
  try {
    await send(false);
  } catch (e) {
    if (e instanceof ApiError && (e.status === 503 || (e.status === 409 && e.code !== "busy"))) {
      const local = await confirm({
        title: "Delete only the local copy?",
        message: `${e.message}. The holylabs copy of its fields then stays (delete it later when FASRC is connected).`,
        tone: "danger", confirmLabel: "Delete local copy",
      });
      if (!local) return false;
      try { await send(true); } catch (e2) { toast.error(e2 instanceof Error ? e2.message : String(e2)); return false; }
    } else {
      toast.error(e instanceof Error ? e.message : String(e));
      return false;
    }
  }
  toast.success(`Deleted the study “${study.name}”`);
  invalidate(STUDIES_URL);
  return true;
}
