import { useState } from "react";
import { Check, CircleAlert, LoaderCircle, ShieldCheck, X } from "lucide-react";
import type { ApprovalDecision, ToolAction } from "../types";

interface ApprovalCardProps {
  actions: ToolAction[];
  busy: boolean;
  onResolve: (decisions: ApprovalDecision[]) => void;
}

export default function ApprovalCard({ actions, busy, onResolve }: ApprovalCardProps) {
  const [decisions, setDecisions] = useState<Array<ApprovalDecision | null>>(
    () => actions.map(() => null),
  );

  function choose(index: number, decision: ApprovalDecision) {
    setDecisions((current) =>
      current.map((item, position) => (position === index ? decision : item)),
    );
  }

  const complete = decisions.every((decision) => decision !== null);
  const selectedDecisions = decisions.filter(
    (decision): decision is ApprovalDecision => decision !== null,
  );

  return (
    <section className="approval-card" aria-label="Tool approval required">
      <div className="approval-heading">
        <div className="approval-shield"><ShieldCheck size={18} /></div>
        <div>
          <strong>Approval needed</strong>
          <p>The agent wants to use an external tool.</p>
        </div>
        <span className="approval-badge">REVIEW</span>
      </div>

      <div className="approval-actions">
        {actions.map((action, index) => {
          const query = typeof action.arguments.query === "string"
            ? action.arguments.query
            : null;
          const selected = decisions[index];
          return (
            <div className="tool-action" key={`${action.tool}-${index}`}>
              <div className="tool-action-title">
                <span className="tool-icon"><CircleAlert size={15} /></span>
                <strong>{action.tool.replaceAll("_", " ")}</strong>
              </div>
              {query !== null && (
                <div className="tool-query">
                  <span>PROPOSED QUERY</span>
                  {selected?.type === "edit" ? (
                    <input
                      aria-label={`Replacement query for ${action.tool}`}
                      value={selected.query ?? ""}
                      onChange={(event) =>
                        choose(index, { type: "edit", query: event.target.value })
                      }
                    />
                  ) : (
                    <p>{query}</p>
                  )}
                </div>
              )}
              <div className="decision-row">
                <button
                  className={`decision-button approve${selected?.type === "approve" ? " selected" : ""}`}
                  onClick={() => choose(index, { type: "approve" })}
                  disabled={busy}
                >
                  <Check size={14} /> Approve
                </button>
                {query !== null && (
                  <button
                    className={`decision-button${selected?.type === "edit" ? " selected" : ""}`}
                    onClick={() => choose(index, { type: "edit", query })}
                    disabled={busy}
                  >
                    Edit query
                  </button>
                )}
                <button
                  className={`decision-button reject${selected?.type === "reject" ? " selected" : ""}`}
                  onClick={() => choose(index, { type: "reject" })}
                  disabled={busy}
                >
                  <X size={14} /> Reject
                </button>
              </div>
            </div>
          );
        })}
      </div>
      <button
        className="primary-button approval-submit"
        disabled={
          !complete ||
          busy ||
          decisions.some(
            (decision) => decision?.type === "edit" && !decision.query?.trim(),
          )
        }
        onClick={() => onResolve(selectedDecisions)}
      >
        {busy ? <LoaderCircle className="spin" size={16} /> : <ShieldCheck size={16} />}
        {busy ? "Working…" : "Submit decisions"}
      </button>
    </section>
  );
}
