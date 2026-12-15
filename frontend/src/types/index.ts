export type NavTab = "chat" | "knowledge" | "agents" | "settings";

export interface HealthStatus {
  status: string;
  app_name: string;
  environment: string;
  version: string;
  groq_configured: boolean;
  groq_model: string;
  timestamp: string;
}

export interface Citation {
  source_type?: "document" | "mcp_tool";
  document_id?: string;
  filename?: string;
  page_number?: number;
  score?: number;
  tool?: string;
  arguments?: Record<string, unknown>;
  excerpt?: string;
}

export interface RetrievedChunk {
  chunk_id: string;
  text: string;
  score: number;
  document_id: string;
  filename: string;
  page_number: number;
  chunk_index: number;
}

export interface TraceStep {
  node: string;
  [key: string]: unknown;
}

export interface ChatResponse {
  query: string;
  answer: string;
  route: string;
  plan: Record<string, unknown>;
  rewritten_query: string;
  citations: Citation[];
  retrieved_documents: RetrievedChunk[];
  relevant_documents: RetrievedChunk[];
  grading_result: Record<string, unknown>;
  selected_tools: Array<{ name: string; arguments: Record<string, unknown> }>;
  tool_results: Array<Record<string, unknown>>;
  retrieval_attempts: number;
  verification_status: string;
  execution_trace: TraceStep[];
  model: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string;
  metadata?: ChatResponse;
}

export interface DocumentItem {
  document_id: string;
  filename: string;
  file_type: string;
  file_hash: string;
  chunk_count: number;
  page_count: number;
}

export interface DocumentListResponse {
  documents: DocumentItem[];
  total: number;
  total_chunks: number;
}

export interface DiscoveredTool {
  name: string;
  description: string;
  input_schema: Record<string, unknown>;
}

export interface AgentStatusSnapshot {
  status: string;
  current_stage: string;
  last_query: string;
  route: string;
  plan: Record<string, unknown>;
  rewritten_query: string;
  retrieved_documents: RetrievedChunk[];
  grading_result: Record<string, unknown>;
  selected_tools: Array<{ name: string; arguments: Record<string, unknown> }>;
  tool_results: Array<Record<string, unknown>>;
  retrieval_attempts: number;
  verification_status: string;
  execution_trace: TraceStep[];
  discovered_tools: DiscoveredTool[];
  updated_at: string;
}

export interface RuntimeSettings {
  groq_model: string;
  temperature: number;
  retrieval_top_k: number;
  use_hybrid_search: boolean;
  hybrid_alpha: number;
  max_retrieval_attempts: number;
  max_verification_attempts: number;
  enable_verification: boolean;
  enabled_tools: string[] | null;
}

export interface StreamStageEvent {
  stage: string;
  route: string;
  retrieval_attempts: number;
  verification_status: string;
  execution_trace: TraceStep[];
}
