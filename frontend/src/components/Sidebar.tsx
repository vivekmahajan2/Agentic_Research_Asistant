import { Activity, Database, MessageSquare, Settings, Sparkles } from "lucide-react";
import type { HealthStatus, NavTab } from "../types";

interface SidebarProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  health: HealthStatus | null;
  documentCount: number;
}

const NAV_ITEMS: Array<{ id: NavTab; label: string; icon: typeof MessageSquare }> = [
  { id: "chat", label: "Research Chat", icon: MessageSquare },
  { id: "knowledge", label: "Knowledge Base", icon: Database },
  { id: "agents", label: "Agent Execution", icon: Activity },
  { id: "settings", label: "Settings", icon: Settings },
];

export function Sidebar({
  activeTab,
  onSelectTab,
  health,
  documentCount,
}: SidebarProps) {
  return (
    <aside className="flex w-full flex-col border-b border-slate-800 bg-slate-900/90 md:w-64 md:border-r md:border-b-0">
      <div className="flex items-center gap-3 border-b border-slate-800 px-5 py-4">
        <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-500/20 text-indigo-400">
          <Sparkles className="h-5 w-5" />
        </div>
        <div>
          <h1 className="text-sm font-semibold text-slate-100">
            Agentic Research
          </h1>
          <p className="text-xs text-slate-400">LangGraph + RAG + MCP</p>
        </div>
      </div>

      <nav className="flex flex-row gap-1 overflow-x-auto p-3 md:flex-1 md:flex-col">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              className={`flex items-center justify-between gap-2 rounded-lg px-3 py-2.5 text-left text-sm font-medium transition-colors whitespace-nowrap ${
                isActive
                  ? "bg-indigo-600 text-white shadow-sm"
                  : "text-slate-300 hover:bg-slate-800 hover:text-white"
              }`}
            >
              <span className="flex items-center gap-2.5">
                <Icon className="h-4 w-4" />
                {item.label}
              </span>
              {item.id === "knowledge" && (
                <span
                  className={`rounded-full px-2 py-0.5 text-xs ${
                    isActive
                      ? "bg-indigo-500 text-white"
                      : "bg-slate-800 text-slate-400"
                  }`}
                >
                  {documentCount}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      <div className="hidden border-t border-slate-800 p-4 text-xs md:block">
        <div className="flex items-center justify-between text-slate-400">
          <span>API Status</span>
          <span
            className={`inline-flex items-center gap-1.5 font-medium ${
              health?.status === "ok" ? "text-emerald-400" : "text-rose-400"
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                health?.status === "ok" ? "bg-emerald-400" : "bg-rose-400"
              }`}
            />
            {health?.status === "ok" ? "Online" : "Offline"}
          </span>
        </div>
        <div className="mt-2 flex items-center justify-between text-slate-400">
          <span>Groq Key</span>
          <span
            className={
              health?.groq_configured ? "text-emerald-400" : "text-amber-400"
            }
          >
            {health?.groq_configured ? "Configured" : "Missing"}
          </span>
        </div>
        {health?.groq_model && (
          <p className="mt-2 truncate text-[11px] text-slate-500">
            Model: {health.groq_model}
          </p>
        )}
      </div>
    </aside>
  );
}
