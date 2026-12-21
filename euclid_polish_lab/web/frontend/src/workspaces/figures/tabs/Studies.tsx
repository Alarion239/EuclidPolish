/* Figures › Studies (`/figures/studies`): frozen comparisons of models for
 * the paper. Without `?study=` the list of studies (open, delete —
 * confirmed); with `?study=<id>` one study: a battery study's tables and
 * figures, or an older study's charts drawn from its frozen numbers with
 * their exports, and its attached fields. Opening the
 * tab or a study reads only: it never starts a job and never fetches a
 * field. */
import { useUrlState } from "../../../hooks/useUrlState";
import { Page } from "../../../ui";
import { StudyList } from "../studies/StudyList";
import { StudyView } from "../studies/StudyView";
import "../figures.css";
import "../studies/studies.css";

export default function Studies() {
  const [study] = useUrlState("study", "");
  return (
    <Page className="fig-page stu-page">
      {study ? <StudyView id={study} /> : <StudyList />}
    </Page>
  );
}
