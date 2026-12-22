/* Models › Train › "Where and how long": the partition (the free test
   partition unless a billed one is chosen), the resources per model and the
   advice from past runs.

   The resources start from the last finished batch of the same kind, else from
   the step's defaults; another mode or length re-seeds them until they are
   typed. A time nobody typed is cut to the test partition's 12 h there. A link
   may set them: ?cpus=, ?memory=, ?time_limit= (a failed run's "Repeat with
   48G" or "Repeat with 21 h"; ?mem= and ?time= are the same). A linked time
   over 12 h takes the billed partition unless the other one is chosen. */
import { useEffect, useState } from "react";
import { useUrlState } from "../../hooks/useUrlState";
import { Card, CardBody, CardHead, Field, Input, NumberField, Segmented } from "../../ui";
import { Term } from "../../ui/Term";
import type { Step } from "../runs/steps/stepForm";
import { ResourceAdvice } from "../shared/ResourceAdvice";
import type { AdviceField, Recommendation } from "../shared/resourceAdviceModel";
import type { TrainingJob } from "./api";
import { defaultResources, type Resources, type TrainMode } from "./trainModel";
import { TEST_LIMIT_S, TEST_LIMIT_TEXT, durationSeconds, fitTime, resourceErrors, type TestLimits } from "./trainSummary";

/** The resources this form edits (the GPU count is fixed per model). */
const ADVICE_FIELDS: readonly AdviceField[] = ["n_cpus", "memory", "time_limit"];

export type TrainStep = Step & { test_partition?: string | null; test_cpus_per_gpu?: number | null };

type Seeded = {
  values: Resources;
  /** The job they come from; null = the step's defaults. */
  from: string | null;
  /** `from` is the job being cloned, not the last finished one. */
  cloned: boolean;
  /** What they were seeded for; null once they are no longer re-seeded. */
  seed: string | null;
  typed: boolean;
};

export function useTrainResources({ step, jobs, mode, steps }: { step: TrainStep; jobs: readonly TrainingJob[]; mode: TrainMode; steps: string }) {
  const [chosen, setPartition] = useState<string | null>(null);
  const [state, setState] = useState<Seeded | null>(null);
  const [cpus, setCpus] = useUrlState("cpus", "");
  const [memShort, setMemShort] = useUrlState("mem", "");
  const [timeShort, setTimeShort] = useUrlState("time", "");
  const [memory, setMemory] = useUrlState("memory", "");
  const [timeLimit, setTimeLimit] = useUrlState("time_limit", "");
  const mem = memory || memShort, time = timeLimit || timeShort;
  const seed = mode === "continue" ? "continue" : `new ${steps}`;
  useEffect(() => {
    if (state && (state.seed == null || state.seed === seed)) return;
    const { from, ...values } = defaultResources(jobs, mode, step.defaults, Number(steps));
    // Decided on the latest state, not this render's: a clone taken in the same
    // pass (React runs effects twice in development) must not be seeded over.
    setState((s) => (s && (s.seed == null || s.seed === seed) ? s : { values, from, cloned: false, seed, typed: false }));
  }, [jobs, state, seed, step.defaults, mode, steps]);

  const tooLong = !!step.test_partition && (durationSeconds(time) ?? 0) > TEST_LIMIT_S;
  const partition = chosen ?? (step.test_partition && !tooLong ? step.test_partition : step.defaults.partition);
  const onTest = !!step.test_partition && partition === step.test_partition;
  const base = state && (state.typed ? state.values : fitTime(state.values, onTest));
  const linked: Partial<Resources> = { ...(cpus ? { n_cpus: cpus } : {}), ...(mem ? { memory: mem } : {}), ...(time ? { time_limit: time } : {}) };
  const res: Resources | null = base && { ...base, ...linked };
  const dropLinked = () => { setCpus(""); setMemShort(""); setTimeShort(""); setMemory(""); setTimeLimit(""); };
  return {
    partition, setPartition, onTest, res,
    errors: res ? resourceErrors(step, res, onTest) : {},
    from: state?.from ?? null,
    cloned: state?.cloned ?? false,
    /** The linked time that took the billed partition. */
    moved: chosen === null && tooLong ? time : null,
    /** The time was cut to fit the test partition. */
    cut: !!state && !state.typed && !time && state.values.time_limit !== base?.time_limit ? state.values.time_limit : null,
    linked,
    /** Typed or applied advice: kept as they are from now on. */
    own: (values: Resources) => { dropLinked(); setState((s) => ({ values, from: s?.from ?? null, cloned: s?.cloned ?? false, seed: null, typed: true })); },
    /** A cloned job's, or the step's defaults (`from` null). */
    take: (values: Partial<Resources>, from: string | null) => setState((s) => ({
      values: { ...(s?.values ?? { n_cpus: String(step.defaults.n_cpus), memory: step.defaults.memory, time_limit: step.defaults.time_limit }), ...values },
      from, cloned: from !== null, seed: null, typed: false,
    })),
    dropLinked,
  };
}

export type TrainResources = ReturnType<typeof useTrainResources>;

export function WhereCard({ step, resources, mode, params, noAdvice, limits, onAdvice }: {
  step: TrainStep; resources: TrainResources; mode: TrainMode;
  /** What the advisor is asked about. */
  params: Record<string, string>;
  /** Why the advisor is not asked, if it is not. */
  noAdvice: string | null;
  limits: TestLimits | null | undefined;
  onAdvice: (rec: Recommendation | null) => void;
}) {
  const { res, errors, partition, onTest, from, cloned, moved, linked, cut, own } = resources;
  if (!res) return null;
  // Not known: no number is stated.
  const perSlice = limits?.cpus_per_gpu ?? step.test_cpus_per_gpu;
  const slices = perSlice ? Math.ceil((Number(res.n_cpus) || 1) / perSlice) : null;
  const kind = mode === "continue" ? "continue job" : "new batch";
  const source = !from ? "The defaults of the step" : cloned ? `As the cloned job ${from}` : `As job ${from} (the last finished ${kind})`;
  const link = "Set by the link that opened this page";
  return (
    <Card>
      <CardHead title="Where and how long" sub={<>per model on <Term id="fasrc" /></>} />
      <CardBody>
        <div className="mdl-stack mdl-stack--tight">
          {step.test_partition ? (
            <div className="trn-partition">
              <span className="trn-partition__label">Run on</span>
              <Segmented<string> aria-label="Run on" value={partition} onChange={resources.setPartition}
                options={[
                  { value: step.test_partition, label: `${step.test_partition} · free, max 12 h` },
                  { value: step.defaults.partition, label: `${step.defaults.partition} · billed` },
                ]} />
              <span className="trn-partition__note">
                {!onTest ? "1 whole GPU" : slices === null ? "GPU slices of an A100" : slices === 1 ? "1 GPU slice of an A100"
                  : `${slices} GPU slices of an A100 booked (for ${res.n_cpus} CPUs); training uses one`}
              </span>
            </div>
          ) : <p className="mdl-note">{partition} partition, 1 GPU per model</p>}
          {moved && (
            <p className="mdl-note">
              The billed partition is chosen: the linked time limit of {moved} is over the {TEST_LIMIT_TEXT} of {step.test_partition}.
            </p>
          )}
          <div className="mdl-form trn-resources">
            <Field label="CPUs / model" error={errors.n_cpus}
              description={linked.n_cpus ? link : source}>
              <NumberField value={res.n_cpus} onChange={(v) => own({ ...res, n_cpus: v })} min={1} />
            </Field>
            <Field label="Memory / model" error={errors.memory} description={linked.memory ? link : undefined}><Input value={res.memory} onChange={(v) => own({ ...res, memory: v })} /></Field>
            <Field label="Time limit / model" error={errors.time_limit}
              description={linked.time_limit ? link : cut ? `Cut from ${cut} to ${TEST_LIMIT_TEXT} here` : undefined}>
              <Input value={res.time_limit} onChange={(v) => own({ ...res, time_limit: v })} />
            </Field>
          </div>
          {noAdvice ? <p className="mdl-note">{noAdvice}</p>
            : <ResourceAdvice stepId="ensemble_train" params={params} fields={ADVICE_FIELDS} perTask="model" partition={partition}
                onAnswer={onAdvice}
                resources={{ n_cpus: res.n_cpus, n_gpus: String(step.fixed_gpus ?? 1), memory: res.memory, time_limit: res.time_limit }}
                onApply={(r) => own({ n_cpus: r.n_cpus, memory: r.memory, time_limit: r.time_limit })} />}
        </div>
      </CardBody>
    </Card>
  );
}
