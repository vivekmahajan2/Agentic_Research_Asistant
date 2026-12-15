import type {
  AgentStatusSnapshot,
  ChatResponse,
  DocumentListResponse,
  HealthStatus,
  RuntimeSettings,
  StreamStageEvent,
} from "../types";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Request failed with status ${res.status}`;
    try {
      const payload = (await res.json()) as { detail?: string };
      if (payload.detail) {
        detail = payload.detail;
      }
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch(`${API_BASE}/api/health`);
  return handleResponse<HealthStatus>(res);
}

export async function fetchDocuments(): Promise<DocumentListResponse> {
  const res = await fetch(`${API_BASE}/api/documents`);
  return handleResponse<DocumentListResponse>(res);
}

export async function uploadDocument(file: File): Promise<Record<string, unknown>> {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch(`${API_BASE}/api/documents/upload`, {
    method: "POST",
    body: formData,
  });
  return handleResponse<Record<string, unknown>>(res);
}

export async function deleteDocument(documentId: string): Promise<void> {
  const res = await fetch(`${API_BASE}/api/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
  });
  await handleResponse<Record<string, unknown>>(res);
}

export async function fetchAgentStatus(): Promise<AgentStatusSnapshot> {
  const res = await fetch(`${API_BASE}/api/agents/status`);
  return handleResponse<AgentStatusSnapshot>(res);
}

export async function fetchSettings(): Promise<RuntimeSettings> {
  const res = await fetch(`${API_BASE}/api/settings`);
  return handleResponse<RuntimeSettings>(res);
}

export async function fetchAvailableModels(): Promise<string[]> {
  const res = await fetch(`${API_BASE}/api/models`);
  return handleResponse<string[]>(res);
}

export async function updateSettings(
  updates: Partial<RuntimeSettings>
): Promise<RuntimeSettings> {
  const res = await fetch(`${API_BASE}/api/settings`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(updates),
  });
  return handleResponse<RuntimeSettings>(res);
}

export async function streamChatQuery(
  query: string,
  conversationHistory: Array<{ role: "user" | "assistant"; content: string }>,
  callbacks: {
    onStage: (stage: StreamStageEvent) => void;
    onFinal: (finalPayload: ChatResponse) => void;
  }
): Promise<void> {
  const res = await fetch(`${API_BASE}/api/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query,
      conversation_history: conversationHistory,
    }),
  });

  if (!res.ok || !res.body) {
    await handleResponse(res);
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const processBlock = (rawBlock: string) => {
    const lines = rawBlock.split("\n");
    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (dataLines.length === 0) {
      return;
    }

    const parsed = JSON.parse(dataLines.join("\n")) as unknown;
    if (eventName === "stage") {
      callbacks.onStage(parsed as StreamStageEvent);
    } else if (eventName === "final") {
      callbacks.onFinal(parsed as ChatResponse);
    } else if (eventName === "error") {
      const errObj = parsed as { detail?: string };
      throw new Error(errObj.detail || "Streaming error occurred");
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() ?? "";
    for (const block of blocks) {
      if (block.trim()) {
        processBlock(block);
      }
    }
  }

  if (buffer.trim()) {
    processBlock(buffer);
  }
}
