import { useState } from "react";
import { AgentDashboard } from "./components/AgentDashboard";
import { ChatInterface } from "./components/ChatInterface";
import { KnowledgeBase } from "./components/KnowledgeBase";
import { SettingsPanel } from "./components/SettingsPanel";
import { Sidebar } from "./components/Sidebar";
import { useResearchAssistant } from "./hooks/useResearchAssistant";
import type { NavTab } from "./types";

export function App() {
  const [activeTab, setActiveTab] = useState<NavTab>("chat");
  const {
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
    refreshAll,
    sendMessage,
    handleUpload,
    handleDeleteDocument,
    handleSaveSettings,
    clearConversation,
  } = useResearchAssistant();

  return (
    <div className="flex h-screen flex-col bg-slate-950 text-slate-100 md:flex-row">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        health={health}
        documentCount={documents.total}
      />

      <main className="flex-1 overflow-hidden">
        {activeTab === "chat" && (
          <ChatInterface
            messages={messages}
            isSending={isSending}
            liveStage={liveStage}
            error={error}
            onSendMessage={sendMessage}
            onClearConversation={clearConversation}
          />
        )}

        {activeTab === "knowledge" && (
          <KnowledgeBase
            documents={documents}
            isUploading={isUploading}
            onUpload={handleUpload}
            onDelete={handleDeleteDocument}
            onRefresh={refreshAll}
          />
        )}

        {activeTab === "agents" && (
          <AgentDashboard status={agentStatus} onRefresh={refreshAll} />
        )}

        {activeTab === "settings" && (
          <SettingsPanel
            settings={settings}
            availableModels={availableModels}
            discoveredTools={agentStatus?.discovered_tools ?? []}
            isSaving={isSavingSettings}
            onSave={handleSaveSettings}
          />
        )}
      </main>
    </div>
  );
}

export default App;
