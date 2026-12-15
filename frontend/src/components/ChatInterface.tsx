import { FormEvent, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  AlertCircle,
  BookOpen,
  CheckCircle2,
  Loader2,
  Send,
  Trash2,
  Wrench,
} from "lucide-react";
import type { ChatMessage } from "../types";

interface ChatInterfaceProps {
  messages: ChatMessage[];
  isSending: boolean;
  liveStage: string;
  error: string | null;
  onSendMessage: (query: string) => Promise<void>;
  onClearConversation: () => void;
}

const SAMPLE_PROMPTS = [
  "Summarize the main architecture described in my uploaded documents.",
  "Calculate (1450 * 0.18) + sqrt(625) using the calculator tool.",
  "Search GitHub for popular LangGraph Agentic RAG repositories.",
];

export function ChatInterface({
  messages,
  isSending,
  liveStage,
  error,
  onSendMessage,
  onClearConversation,
}: ChatInterfaceProps) {
  const [input, setInput] = useState("");
  const endRef = useRef<HTMLDivElement | null>(null);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isSending) return;
    const text = input;
    setInput("");
    await onSendMessage(text);
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  return (
    <div className="flex h-full flex-col">
      <header className="flex items-center justify-between border-b border-slate-800 px-6 py-4">
        <div>
          <h2 className="text-lg font-semibold text-slate-100">
            Research Assistant Chat
          </h2>
          <p className="text-xs text-slate-400">
            Adaptive LangGraph RAG with hybrid search, MCP tools, and answer verification
          </p>
        </div>
        {messages.length > 0 && (
          <button
            type="button"
            onClick={onClearConversation}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-700"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear Chat
          </button>
        )}
      </header>

      {error && (
        <div className="mx-6 mt-4 flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-950/50 px-4 py-3 text-sm text-rose-200">
          <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
          <span>{error}</span>
        </div>
      )}

      <div className="flex-1 overflow-y-auto px-6 py-5 space-y-5">
        {messages.length === 0 ? (
          <div className="mx-auto mt-10 max-w-2xl rounded-2xl border border-slate-800 bg-slate-900/60 p-8 text-center">
            <h3 className="text-base font-semibold text-slate-100">
              Ask a research question
            </h3>
            <p className="mt-2 text-sm text-slate-400">
              The assistant automatically decides whether to search your uploaded
              documents, call MCP tools (Web Search, Calculator, GitHub Search), or
              combine multiple sources.
            </p>
            <div className="mt-6 grid gap-2.5 text-left">
              {SAMPLE_PROMPTS.map((sample) => (
                <button
                  key={sample}
                  type="button"
                  onClick={() => setInput(sample)}
                  className="rounded-xl border border-slate-800 bg-slate-950/70 px-4 py-3 text-xs text-slate-300 transition hover:border-indigo-500/60 hover:text-white"
                >
                  {sample}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) => (
            <div
              key={msg.id}
              className={`flex ${
                msg.role === "user" ? "justify-end" : "justify-start"
              }`}
            >
              <div
                className={`max-w-3xl rounded-2xl px-4 py-3.5 text-sm shadow-sm ${
                  msg.role === "user"
                    ? "bg-indigo-600 text-white"
                    : "border border-slate-800 bg-slate-900/90 text-slate-100"
                }`}
              >
                {msg.role === "user" ? (
                  <p className="whitespace-pre-wrap">{msg.content}</p>
                ) : (
                  <div className="space-y-3">
                    <div className="markdown-body leading-relaxed">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {msg.content}
                      </ReactMarkdown>
                    </div>

                    {msg.metadata && (
                      <div className="border-t border-slate-800 pt-3 space-y-2.5">
                        <div className="flex flex-wrap items-center gap-2 text-[11px]">
                          <span className="rounded-md bg-slate-800 px-2 py-0.5 text-slate-300">
                            Route: {msg.metadata.route || "n/a"}
                          </span>
                          <span className="rounded-md bg-slate-800 px-2 py-0.5 text-slate-300">
                            Attempts: {msg.metadata.retrieval_attempts}
                          </span>
                          <span className="inline-flex items-center gap-1 rounded-md bg-emerald-950/60 px-2 py-0.5 text-emerald-300 border border-emerald-700/40">
                            <CheckCircle2 className="h-3 w-3" />
                            Verification: {msg.metadata.verification_status}
                          </span>
                        </div>

                        {msg.metadata.citations.length > 0 && (
                          <div className="space-y-1.5">
                            <p className="text-xs font-medium text-slate-400">
                              Sources & Citations
                            </p>
                            <div className="grid gap-1.5">
                              {msg.metadata.citations.map((cit, idx) => (
                                <div
                                  key={`${msg.id}_cit_${idx}`}
                                  className="rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs text-slate-300"
                                >
                                  <div className="flex items-center gap-1.5 font-medium text-indigo-300">
                                    {cit.source_type === "mcp_tool" ? (
                                      <>
                                        <Wrench className="h-3.5 w-3.5" />
                                        <span>MCP Tool: {cit.tool}</span>
                                      </>
                                    ) : (
                                      <>
                                        <BookOpen className="h-3.5 w-3.5" />
                                        <span>
                                          {cit.filename} (p. {cit.page_number})
                                          {typeof cit.score === "number"
                                            ? ` • score ${cit.score.toFixed(2)}`
                                            : ""}
                                        </span>
                                      </>
                                    )}
                                  </div>
                                  {cit.excerpt && (
                                    <p className="mt-1 line-clamp-2 text-[11px] text-slate-400">
                                      {cit.excerpt}
                                    </p>
                                  )}
                                </div>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          ))
        )}

        {isSending && (
          <div className="flex justify-start">
            <div className="inline-flex items-center gap-2.5 rounded-xl border border-indigo-500/30 bg-indigo-950/40 px-4 py-2.5 text-xs text-indigo-200">
              <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />
              <span>
                Running stage:{" "}
                <strong className="font-semibold capitalize">
                  {liveStage.replace("_", " ") || "planner"}
                </strong>
              </span>
            </div>
          </div>
        )}
        <div ref={endRef} />
      </div>

      <form
        onSubmit={handleSubmit}
        className="border-t border-slate-800 bg-slate-900/60 p-4"
      >
        <div className="mx-auto flex max-w-4xl items-center gap-3">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask about uploaded documents, web research, calculations, or GitHub repos..."
            disabled={isSending}
            className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-4 py-3 text-sm text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none disabled:opacity-60"
          />
          <button
            type="submit"
            disabled={isSending || !input.trim()}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isSending ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Send className="h-4 w-4" />
            )}
            Send
          </button>
        </div>
      </form>
    </div>
  );
}
