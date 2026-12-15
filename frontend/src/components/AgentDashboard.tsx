import { RefreshCw } from "lucide-react";
import type { AgentStatusSnapshot } from "../types";

interface AgentDashboardProps {
  status: AgentStatusSnapshot | null;
  onRefresh: () => Promise<void>;
}

export function AgentDashboard({ status, onRefresh }: AgentDashboardProps) {
  if (!status) {
    return (
      <div className="p-6 text-sm text-slate-400">
        Loading agent execution status...
      </div>
    );
  }

  const chunkGrades = Array.isArray(status.grading_result?.chunk_grades)
    ? (status.grading_result.chunk_grades as Array<Record<string, unknown>>)
    : [];

  return (
    <div className="h-full overflow-y-auto p-6 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-lg font-semibold text-slate-100">
            Agent Execution Dashboard
          </h2>
          <p className="text-xs text-slate-400">
            Live inspection of LangGraph planning, retrieval, grading, MCP tool calls, and verification
          </p>
        </div>
        <button
          type="button"
          onClick={() => void onRefresh()}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh Status
        </button>
      </div>

      {/* Top KPI Summary */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <p className="text-xs text-slate-400">Current Stage</p>
          <p className="mt-1 text-base font-semibold capitalize text-indigo-300">
            {status.current_stage || "idle"}
          </p>
          <p className="mt-0.5 text-[11px] text-slate-500">
            Status: {status.status}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <p className="text-xs text-slate-400">Selected Route</p>
          <p className="mt-1 text-base font-semibold text-slate-100">
            {status.route || "—"}
          </p>
          <p className="mt-0.5 text-[11px] text-slate-500">
            Intent: {String(status.plan?.intent || "Waiting for query")}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <p className="text-xs text-slate-400">Retrieval Attempts</p>
          <p className="mt-1 text-base font-semibold text-slate-100">
            {status.retrieval_attempts}
          </p>
          <p className="mt-0.5 truncate text-[11px] text-slate-500">
            Query: {status.rewritten_query || status.last_query || "—"}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <p className="text-xs text-slate-400">Verification Status</p>
          <p className="mt-1 text-base font-semibold capitalize text-emerald-300">
            {status.verification_status}
          </p>
          <p className="mt-0.5 text-[11px] text-slate-500">
            MCP Tools Discovered: {status.discovered_tools.length}
          </p>
        </div>
      </div>

      {/* Planning & Execution Trace */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-3">
          <h3 className="text-sm font-semibold text-slate-200">
            Planner Decision & Retrieval Query
          </h3>
          <div className="rounded-xl bg-slate-950/80 p-3.5 text-xs text-slate-300 space-y-1.5 border border-slate-800">
            <p>
              <span className="text-slate-500">Original Query:</span>{" "}
              {status.last_query || "—"}
            </p>
            <p>
              <span className="text-slate-500">Active / Rewritten Query:</span>{" "}
              {status.rewritten_query || "—"}
            </p>
            <p>
              <span className="text-slate-500">Reasoning:</span>{" "}
              {String(status.plan?.reasoning || "—")}
            </p>
          </div>

          <h4 className="pt-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            Execution Trace ({status.execution_trace.length} steps)
          </h4>
          {status.execution_trace.length === 0 ? (
            <p className="text-xs text-slate-500">No execution trace yet.</p>
          ) : (
            <div className="space-y-2 max-h-64 overflow-y-auto pr-1">
              {status.execution_trace.map((step, idx) => (
                <div
                  key={`trace_${idx}`}
                  className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 text-xs"
                >
                  <span className="font-semibold text-indigo-300">
                    {idx + 1}. {step.node}
                  </span>
                  <pre className="mt-1 overflow-x-auto text-[11px] text-slate-400">
                    {JSON.stringify(step, null, 2)}
                  </pre>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* MCP Tools Selected & Results */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-3">
          <h3 className="text-sm font-semibold text-slate-200">
            MCP Tools Selected & Execution Results
          </h3>
          {status.selected_tools.length === 0 ? (
            <p className="text-xs text-slate-500">
              No MCP tools were invoked for the latest query.
            </p>
          ) : (
            <div className="space-y-2.5">
              {status.selected_tools.map((tool, idx) => (
                <div
                  key={`sel_${idx}`}
                  className="rounded-lg border border-slate-800 bg-slate-950/80 p-3 text-xs"
                >
                  <p className="font-semibold text-amber-300">
                    Tool: {tool.name}
                  </p>
                  <pre className="mt-1 overflow-x-auto text-[11px] text-slate-400">
                    Args: {JSON.stringify(tool.arguments)}
                  </pre>
                </div>
              ))}
            </div>
          )}

          {status.tool_results.length > 0 && (
            <div className="space-y-2 max-h-64 overflow-y-auto pr-1">
              {status.tool_results.map((res, idx) => (
                <div
                  key={`tres_${idx}`}
                  className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-slate-200">
                      {String(res.tool)}
                    </span>
                    <span
                      className={
                        res.success ? "text-emerald-400" : "text-rose-400"
                      }
                    >
                      {res.success ? "Success" : "Failed"}
                    </span>
                  </div>
                  <pre className="mt-1.5 overflow-x-auto text-[11px] text-slate-400">
                    {JSON.stringify(res.output ?? res.error, null, 2)}
                  </pre>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Retrieved Chunks & Relevance Grading */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-200">
            Retrieved Chunks ({status.retrieved_documents.length}) & Relevance Grading
          </h3>
          {status.grading_result?.reasoning !== undefined && (
            <span className="text-xs text-slate-400">
              {String(status.grading_result.reasoning)}
            </span>
          )}
        </div>

        {status.retrieved_documents.length === 0 ? (
          <p className="text-xs text-slate-500">
            No document chunks retrieved in the latest run.
          </p>
        ) : (
          <div className="grid gap-3 md:grid-cols-2">
            {status.retrieved_documents.map((chunk) => {
              const grade = chunkGrades.find((g) => g.chunk_id === chunk.chunk_id);
              const isRel = grade ? Boolean(grade.relevant) : undefined;
              return (
                <div
                  key={chunk.chunk_id}
                  className="rounded-xl border border-slate-800 bg-slate-950/80 p-3.5 text-xs space-y-1.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-indigo-300 truncate">
                      {chunk.filename} (p. {chunk.page_number})
                    </span>
                    <div className="flex items-center gap-2 shrink-0">
                      <span className="text-slate-400">
                        score {chunk.score.toFixed(3)}
                      </span>
                      {isRel !== undefined && (
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                            isRel
                              ? "bg-emerald-950 text-emerald-300 border border-emerald-700/40"
                              : "bg-rose-950 text-rose-300 border border-rose-700/40"
                          }`}
                        >
                          {isRel ? "Relevant" : "Filtered"}
                        </span>
                      )}
                    </div>
                  </div>
                  <p className="line-clamp-4 text-slate-300">{chunk.text}</p>
                  {grade?.reason !== undefined && (
                    <p className="text-[11px] text-slate-500">
                      Grade reason: {String(grade.reason)}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
