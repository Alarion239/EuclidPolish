/* One task parameter of a FASRC step as a form control: its type decides the
 * control, its help and facts sit in the hint. A parameter that names what a
 * run uses without a value (`unset`) shows it as the placeholder. */
import type { ReactNode } from "react";
import { Field, Input, NumberField, Segmented, Select, Switch, Textarea } from "../../../ui";
import { humanName, isChanged, paramFacts, type TaskParam } from "./stepForm";
import "./steps.css";

export function ParamField({ param, value, error, onChange, disabled, label = humanName(param.name), changed = isChanged(param, value) }: {
  param: TaskParam; value: string; error?: string; onChange: (v: string) => void; disabled?: boolean;
  label?: string;
  /** Mark the value as changed (by default: from the schema's default). */
  changed?: boolean;
}) {
  const hint = (
    <span className="ops-param__hint">
      {param.help && <span>{param.help}</span>}
      <span className="ops-dim mono">{param.name} · {param.type} · {paramFacts(param)}</span>
    </span>
  );
  let control: ReactNode;
  switch (param.type) {
    case "bool":
      control = <Switch checked={value === "1" || value.toLowerCase() === "true"} disabled={disabled}
        onChange={(on) => onChange(on ? "1" : "0")} aria-label={label} />;
      break;
    case "choice": {
      const options = (param.choices ?? []).map((c) => ({ value: c, label: c }));
      if (param.default == null) options.unshift({ value: "", label: param.unset ? `default (${param.unset})` : "default" });
      control = options.length <= 3 && options.every((o) => o.label.length <= 10)
        ? <Segmented size="sm" value={value} onChange={onChange} disabled={disabled} aria-label={label} options={options} />
        : <Select size="sm" value={value} onChange={onChange} disabled={disabled} options={options} />;
      break;
    }
    case "int":
    case "float":
      control = <NumberField size="sm" value={value} onChange={onChange} disabled={disabled}
        min={param.min} max={param.max} step={param.type === "int" ? 1 : "any"}
        placeholder={param.default == null ? param.unset || "unset" : undefined} aria-label={label} />;
      break;
    case "json":
      control = <Textarea value={value} onChange={onChange} rows={2} disabled={disabled} spellCheck={false}
        className="mono" placeholder={param.default == null ? "unset" : undefined} />;
      break;
    default:
      control = <Input size="sm" value={value} onChange={onChange} disabled={disabled} spellCheck={false}
        autoComplete="off" placeholder={param.default == null ? param.unset || "unset (default)" : undefined} />;
  }
  return (
    <div className="ops-param" data-changed={changed || undefined} data-type={param.type}>
      <Field label={label} hint={hint} error={error}>{control}</Field>
    </div>
  );
}
