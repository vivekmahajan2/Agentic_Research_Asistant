import { useCallback, useEffect, useState } from "react";
import {
  deleteDocument,
  fetchAgentStatus,
  fetchAvailableModels,
  fetchDocuments,
  fetchHealth,
  fetchSettings,
  streamChatQuery,
  updateSettings,
  uploadDocument,
} from "../services/api";
import type {
  AgentStatusSnapshot,
  ChatMessage,
  DocumentListResponse,
  HealthStatus,
  RuntimeSettings,
} from "../types";

export function useResearchAssistant() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [documents, setDocuments] = useState<DocumentListResponse>({
    documents: [],
    total: 0,
    total_chunks: 0,
  });
  const [agentStatus, setAgentStatus] = useState<AgentStatusSnapshot | null>(null);
  const [settings, setSettings] = useState<RuntimeSettings | null>(null);
  const [availableModels, setAvailableModels] = useState<string[]>([
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
  ]);
  const [messages, setMessages] = useState<ChatMessage[]>([]);

  const [isSending, setIsSending] = useState(false);
  const [liveStage, setLiveStage] = useState<string>("");
  const [isUploading, setIsUploading] = useState(false);
  const [isSavingSettings, setIsSavingSettings] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshAll = useCallback(async () => {
    try {
      const [h, d, a, s, m] = await Promise.all([
        fetchHealth(),
        fetchDocuments(),
        fetchAgentStatus(),
        fetchSettings(),
        fetchAvailableModels(),
      ]);
      setHealth(h);
      setDocuments(d);
      setAgentStatus(a);
      setSettings(s);
      if (m.length > 0) {
        setAvailableModels(m);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to connect to backend API.");
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  const sendMessage = useCallback(
    async (query: string) => {
      const trimmed = query.trim();
      if (!trimmed || isSending) return;

      setError(null);
      setIsSending(true);
      setLiveStage("planner");

      const userMessage: ChatMessage = {
        id: `msg_${Date.now()}_u`,
        role: "user",
        content: trimmed,
        timestamp: new Date().toISOString(),
      };

      const historyPayload = messages.map((m) => ({
        role: m.role,
        content: m.content,
      }));

      setMessages((prev) => [...prev, userMessage]);

      try {
        await streamChatQuery(trimmed, historyPayload, {
          onStage: (stageEvent) => {
            setLiveStage(stageEvent.stage);
            setAgentStatus((prev) =>
              prev
                ? {
                    ...prev,
                    status: "running",
                    current_stage: stageEvent.stage,
                    route: stageEvent.route,
                    retrieval_attempts: stageEvent.retrieval_attempts,
                    verification_status: stageEvent.verification_status,
                    execution_trace: stageEvent.execution_trace,
                  }
                : prev
            );
          },
          onFinal: (finalPayload) => {
            const assistantMsg: ChatMessage = {
              id: `msg_${Date.now()}_a`,
              role: "assistant",
              content: finalPayload.answer,
              timestamp: new Date().toISOString(),
              metadata: finalPayload,
            };
            setMessages((prev) => [...prev, assistantMsg]);
            setLiveStage("completed");
          },
        });

        const latestStatus = await fetchAgentStatus();
        setAgentStatus(latestStatus);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to process query.");
      } finally {
        setIsSending(false);
        setLiveStage("");
      }
    },
    [isSending, messages]
  );

  const handleUpload = useCallback(async (file: File) => {
    setError(null);
    setIsUploading(true);
    try {
      await uploadDocument(file);
      const updated = await fetchDocuments();
      setDocuments(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
      throw err;
    } finally {
      setIsUploading(false);
    }
  }, []);

  const handleDeleteDocument = useCallback(async (documentId: string) => {
    setError(null);
    try {
      await deleteDocument(documentId);
      const updated = await fetchDocuments();
      setDocuments(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete document.");
    }
  }, []);

  const handleSaveSettings = useCallback(async (updates: Partial<RuntimeSettings>) => {
    setError(null);
    setIsSavingSettings(true);
    try {
      const updated = await updateSettings(updates);
      setSettings(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save settings.");
      throw err;
    } finally {
      setIsSavingSettings(false);
    }
  }, []);

  const clearConversation = useCallback(() => {
    setMessages([]);
    setError(null);
  }, []);

  return {
    health,
    documents,
    agentStatus,
    settings,
    availableModels,
    messages,
    isSending,
    liveStage,
    isUploading,
    isSavingSettings,
    error,
    setError,
    refreshAll,
    sendMessage,
    handleUpload,
    handleDeleteDocument,
    handleSaveSettings,
    clearConversation,
  };
}
