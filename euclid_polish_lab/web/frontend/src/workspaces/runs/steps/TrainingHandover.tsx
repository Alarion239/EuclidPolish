/* Runs › Steps › Train models: training is set up on Models › Train only, so
   the step keeps its address and its past runs and hands over. A run's Clone
   (here, or a `?clone=` link) opens the Train page on that job. */
import { Link, useNavigate } from "react-router-dom";
import { Button, Callout, Card, CardBody, CardHead } from "../../../ui";
import type { HistoryRow } from "../model";
import { StepHistory } from "./StepCard";
import type { Step } from "./stepForm";

export const trainCloneHref = (jobid: string): string => `/models/train?from=${encodeURIComponent(jobid)}`;

export function TrainingHandover({ step }: { step: Step }) {
  const navigate = useNavigate();
  return (
    <Card>
      <CardHead title={step.label} sub={<code className="mono">{step.step_id}</code>} />
      <CardBody>
        <div className="ops-step">
          <Callout tone="info" title="Training is set up in Models › Train"
            action={<Button asChild size="sm" variant="primary"><Link to="/models/train">Set up in Models › Train</Link></Button>}>
            It has the recipes, the free test partition and a preview of what will be submitted.
          </Callout>
          <h3 className="ops-step__runs">Previous runs</h3>
          <StepHistory step={step} onClone={(row: HistoryRow) => navigate(trainCloneHref(String(row.jobid)))} />
        </div>
      </CardBody>
    </Card>
  );
}
