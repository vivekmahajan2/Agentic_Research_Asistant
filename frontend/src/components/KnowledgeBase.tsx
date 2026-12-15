import { ChangeEvent, useState } from "react";
import {
  CheckCircle2,
  FileText,
  Loader2,
  RefreshCw,
  Trash2,
  UploadCloud,
} from "lucide-react";
import type { DocumentListResponse } from "../types";

interface KnowledgeBaseProps {
  documents: DocumentListResponse;
  isUploading: boolean;
  onUpload: (file: File) => Promise<void>;
  onDelete: (documentId: string) => Promise<void>;
  onRefresh: () => Promise<void>;
}

export function KnowledgeBase({
  documents,
  isUploading,
  onUpload,
  onDelete,
  onRefresh,
}: KnowledgeBaseProps) {
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const handleFileChange = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setStatusMessage(null);
    try {
      await onUpload(file);
      setStatusMessage(`Successfully indexed "${file.name}".`);
    } catch {
      // Error surfaced via parent banner
    } finally {
      e.target.value = "";
    }
  };

  const handleDeleteClick = async (documentId: string) => {
    setDeletingId(documentId);
    setStatusMessage(null);
    try {
      await onDelete(documentId);
      setStatusMessage(`Deleted document ${documentId}.`);
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="h-full overflow-y-auto p-6 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-lg font-semibold text-slate-100">
            Knowledge Base
          </h2>
          <p className="text-xs text-slate-400">
            Upload PDF or TXT files for chunking, embedding, and hybrid ChromaDB retrieval
          </p>
        </div>
        <button
          type="button"
          onClick={() => void onRefresh()}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh
        </button>
      </div>

      <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-slate-700 bg-slate-900/60 p-8 text-center transition hover:border-indigo-500/70 hover:bg-slate-900">
        {isUploading ? (
          <Loader2 className="h-8 w-8 animate-spin text-indigo-400" />
        ) : (
          <UploadCloud className="h-8 w-8 text-indigo-400" />
        )}
        <span className="mt-3 text-sm font-medium text-slate-200">
          {isUploading
            ? "Extracting, chunking, and embedding document..."
            : "Click to upload a PDF or TXT document"}
        </span>
        <span className="mt-1 text-xs text-slate-400">
          Duplicate files are automatically detected and prevented
        </span>
        <input
          type="file"
          accept=".pdf,.txt"
          disabled={isUploading}
          onChange={handleFileChange}
          className="hidden"
        />
      </label>

      {statusMessage && (
        <div className="flex items-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-950/40 px-4 py-3 text-sm text-emerald-200">
          <CheckCircle2 className="h-4 w-4 text-emerald-400" />
          <span>{statusMessage}</span>
        </div>
      )}

      <div className="rounded-2xl border border-slate-800 bg-slate-900/70">
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
          <h3 className="text-sm font-semibold text-slate-200">
            Indexed Documents ({documents.total})
          </h3>
          <span className="text-xs text-slate-400">
            Total Chunks: {documents.total_chunks}
          </span>
        </div>

        {documents.documents.length === 0 ? (
          <div className="p-8 text-center text-sm text-slate-400">
            No documents indexed yet. Upload a PDF or TXT file above to get started.
          </div>
        ) : (
          <div className="divide-y divide-slate-800">
            {documents.documents.map((doc) => (
              <div
                key={doc.document_id}
                className="flex flex-wrap items-center justify-between gap-4 px-5 py-4"
              >
                <div className="flex items-start gap-3">
                  <div className="mt-0.5 rounded-lg bg-slate-800 p-2 text-indigo-400">
                    <FileText className="h-4 w-4" />
                  </div>
                  <div>
                    <p className="text-sm font-medium text-slate-100">
                      {doc.filename}
                    </p>
                    <p className="mt-0.5 text-xs text-slate-400">
                      ID: <code className="text-slate-300">{doc.document_id}</code>{" "}
                      • Type: {doc.file_type.toUpperCase()} • Pages: {doc.page_count} •
                      Chunks: {doc.chunk_count}
                    </p>
                  </div>
                </div>

                <button
                  type="button"
                  disabled={deletingId === doc.document_id}
                  onClick={() => void handleDeleteClick(doc.document_id)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/30 bg-rose-950/40 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-900/60 disabled:opacity-50"
                >
                  {deletingId === doc.document_id ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Trash2 className="h-3.5 w-3.5" />
                  )}
                  Delete
                </button>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
