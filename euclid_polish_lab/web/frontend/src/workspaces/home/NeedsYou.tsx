/* One row per problem: what, what it costs, and a link that names the action.
 * Links only, so opening Home starts nothing. */
import { Link } from "react-router-dom";
import { Badge, Button } from "../../ui";
import { SEVERITY_WORD, type Need } from "./needs";

export function NeedsYou({ rows, checking, onLog }: { rows: readonly Need[]; checking: boolean; onLog: () => void }) {
  return (
    <section className="home-section" aria-labelledby="home-needs-title">
      <h2 id="home-needs-title" className="home-section__title">Needs you</h2>
      {rows.length === 0 ? <p className="home__running">{checking ? "Checking…" : "Nothing needs you."}</p> : (
        <ul className="home-needs" aria-label="Problems, most serious first">
          {rows.map((r) => (
            <li key={r.id} className="home-needs__row">
              <span className="home-needs__severity">
                <Badge size="sm" tone={r.severity === "blocks" ? "bad" : r.severity === "numbers" ? "warn" : "neutral"}>
                  {SEVERITY_WORD[r.severity]}
                </Badge>
              </span>
              <span className="home-needs__what">
                <strong>{r.problem}</strong>
                <span className="home-needs__why">{r.consequence}</span>
              </span>
              <span className="home-needs__action">
                {r.log ? <Button size="sm" onClick={onLog}>{r.action}</Button>
                  : <Button asChild size="sm"><Link to={r.to}>{r.action}</Link></Button>}
              </span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
