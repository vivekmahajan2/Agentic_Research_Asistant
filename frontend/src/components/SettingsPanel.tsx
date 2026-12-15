import { FormEvent, useEffect, useState } from "react";
import { CheckCircle2, Loader2, Save } from "lucide-react";
import type { DiscoveredTool, RuntimeSettings } from "../types";

interface SettingsPanelProps {
  settings: RuntimeSettings | null;
  availableModels: string[];
  discoveredTools: DiscoveredTool[];
  isSaving: boolean;
  onSave: (updates: Partial<RuntimeSettings>) => Promise<void>;
}

const DEFAULT_GROQ_MODELS = [
  "llama-3.3-70b-versatile",
  "llama-3.1-8b-instant",
];

export function SettingsPanel({
  settings,
  availableModels,
  discoveredTools,
  isSaving,
  onSave,
}: SettingsPanelProps) {
  const [form, setForm] = useState<RuntimeSettings | null>(settings);
  const [savedBanner, setSavedBanner] = useState(false);

  useEffect(() => {
    setForm(settings);
  }, [settings]);

  if (!form) {
    return <div className="p-6 text-sm text-slate-400">Loading settings...</div>;
  }

  const allToolNames = discoveredTools.map((t) => t.name);
  const activeToolSet = new Set(form.enabled_tools ?? allToolNames);

  const toggleTool = (toolName: string) => {
    const next = new Set(activeToolSet);
    if (next.has(toolName)) {
      next.delete(toolName);
    } else {
      next.add(toolName);
    }
    setForm({ ...form, enabled_tools: Array.from(next) });
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setSavedBanner(false);
    await onSave(form);
    setSavedBanner(true);
  };

  return (
    <div className="h-full overflow-y-auto p-6">
      <form onSubmit={handleSubmit} className="mx-auto max-w-3xl space-y-6">
        <div>
          <h2 className="text-lg font-semibold text-slate-100">
            Agent & Retrieval Settings
          </h2>
          <p className="text-xs text-slate-400">
            Configure Groq LLM inference, hybrid retrieval weights, iteration caps, and active MCP tools
          </p>
        </div>

        {savedBanner && (
          <div className="flex items-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-950/40 px-4 py-3 text-sm text-emerald-200">
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
            <span>Runtime settings saved.</span>
          </div>
        )}

        {/* LLM Settings */}
        <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
          <h3 className="text-sm font-semibold text-slate-200">
            LLM Configuration (Groq)
          </h3>
          <div className="grid gap-4 sm:grid-cols-2">
            <label className="space-y-1.5 text-xs">
              <span className="text-slate-300">Model</span>
              <select
                value={form.groq_model}
                onChange={(e) => setForm({ ...form, groq_model: e.target.value })}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
              >
                {(availableModels.length > 0 ? availableModels : DEFAULT_GROQ_MODELS).map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            </label>

            <label className="space-y-1.5 text-xs">
              <span className="text-slate-300">
                Temperature ({form.temperature.toFixed(2)})
              </span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={form.temperature}
                onChange={(e) =>
                  setForm({ ...form, temperature: parseFloat(e.target.value) })
                }
                className="w-full accent-indigo-500"
              />
            </label>
          </div>
        </section>

        {/* Retrieval & Agent Iteration Settings */}
        <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
          <h3 className="text-sm font-semibold text-slate-200">
            Retrieval & Agent Limits
          </h3>
          <div className="grid gap-4 sm:grid-cols-3">
            <label className="space-y-1.5 text-xs">
              <span className="text-slate-300">Top-K Chunks</span>
              <input
                type="number"
                min={1}
                max={20}
                value={form.retrieval_top_k}
                onChange={(e) =>
                  setForm({
                    ...form,
                    retrieval_top_k: Math.max(1, Number(e.target.value)),
                  })
                }
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
              />
            </label>

            <label className="space-y-1.5 text-xs">
              <span className="text-slate-300">Max Retrieval Attempts</span>
              <input
                type="number"
                min={1}
                max={10}
                value={form.max_retrieval_attempts}
                onChange={(e) =>
                  setForm({
                    ...form,
                    max_retrieval_attempts: Math.max(1, Number(e.target.value)),
                  })
                }
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
              />
            </label>

            <label className="space-y-1.5 text-xs">
              <span className="text-slate-300">Max Verification Attempts</span>
              <input
                type="number"
                min={1}
                max={5}
                value={form.max_verification_attempts}
                onChange={(e) =>
                  setForm({
                    ...form,
                    max_verification_attempts: Math.max(1, Number(e.target.value)),
                  })
                }
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
              />
            </label>
          </div>

          <div className="flex flex-wrap gap-6 pt-2 text-xs text-slate-300">
            <label className="inline-flex items-center gap-2">
              <input
                type="checkbox"
                checked={form.use_hybrid_search}
                onChange={(e) =>
                  setForm({ ...form, use_hybrid_search: e.target.checked })
                }
                className="accent-indigo-500"
              />
              Enable Hybrid Search (Vector + BM25)
            </label>

            <label className="inline-flex items-center gap-2">
              <input
                type="checkbox"
                checked={form.enable_verification}
                onChange={(e) =>
                  setForm({ ...form, enable_verification: e.target.checked })
                }
                className="accent-indigo-500"
              />
              Enable Answer Verification & Hallucination Guard
            </label>
          </div>
        </section>

        {/* Tool Availability */}
        <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-3">
          <h3 className="text-sm font-semibold text-slate-200">
            MCP Tool Availability
          </h3>
          {discoveredTools.length === 0 ? (
            <p className="text-xs text-slate-500">
              No MCP tools discovered yet.
            </p>
          ) : (
            <div className="grid gap-2.5 sm:grid-cols-2">
              {discoveredTools.map((tool) => (
                <label
                  key={tool.name}
                  className="flex items-start gap-2.5 rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-xs cursor-pointer"
                >
                  <input
                    type="checkbox"
                    checked={activeToolSet.has(tool.name)}
                    onChange={() => toggleTool(tool.name)}
                    className="mt-0.5 accent-indigo-500"
                  />
                  <div>
                    <p className="font-medium text-slate-100">{tool.name}</p>
                    <p className="mt-0.5 line-clamp-2 text-[11px] text-slate-400">
                      {tool.description}
                    </p>
                  </div>
                </label>
              ))}
            </div>
          )}
        </section>

        <div className="flex justify-end">
          <button
            type="submit"
            disabled={isSaving}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            {isSaving ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Save className="h-4 w-4" />
            )}
            Save Settings
          </button>
        </div>
      </form>
    </div>
  );
}
