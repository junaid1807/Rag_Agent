import {
  Bot,
  ChevronDown,
  CircleHelp,
  Clock3,
  MessageSquareText,
  Plus,
  Settings2,
  Trash2,
} from "lucide-react";
import { apiDocsUrl } from "../services/api";
import type { Conversation } from "../types";

interface SidebarProps {
  conversations: Conversation[];
  activeConversationId: string | null;
  connected: boolean;
  onNewChat: () => void;
  onSelectConversation: (id: string) => void;
  onOpenSettings: () => void;
  onClearHistory: () => void;
}

function formatUpdatedAt(timestamp: number): string {
  const date = new Date(timestamp);
  const today = new Date();
  if (date.toDateString() === today.toDateString()) {
    return date.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  }
  return date.toLocaleDateString([], { month: "short", day: "numeric" });
}

export default function Sidebar({
  conversations,
  activeConversationId,
  connected,
  onNewChat,
  onSelectConversation,
  onOpenSettings,
  onClearHistory,
}: SidebarProps) {
  return (
    <aside className="sidebar">
      <div className="brand-row">
        <div className="brand-mark"><Bot size={20} strokeWidth={2.2} /></div>
        <span className="brand-name">rag<span>agent</span></span>
        <button className="icon-button workspace-switch" aria-label="Workspace menu">
          <ChevronDown size={16} />
        </button>
      </div>

      <button className="new-chat-button" onClick={onNewChat}>
        <Plus size={17} />
        <span>New conversation</span>
        <span className="shortcut">⌘ K</span>
      </button>

      <div className="sidebar-section-heading">
        <span>YOUR WORKSPACE</span>
        <button
          className="icon-button subtle-icon"
          onClick={onClearHistory}
          aria-label="Clear conversation history"
          title="Clear conversation history"
          disabled={conversations.length === 0}
        >
          <Trash2 size={14} />
        </button>
      </div>

      <div className="conversation-list">
        {conversations.length === 0 ? (
          <p className="sidebar-empty">Your conversations will appear here.</p>
        ) : (
          conversations.map((conversation) => (
            <button
              className={`conversation-item${conversation.id === activeConversationId ? " active" : ""}`}
              key={conversation.id}
              onClick={() => onSelectConversation(conversation.id)}
            >
              <MessageSquareText size={16} />
              <span className="conversation-title">{conversation.title}</span>
              <span className="conversation-time">{formatUpdatedAt(conversation.updatedAt)}</span>
            </button>
          ))
        )}
      </div>

      <div className="sidebar-bottom">
        <div className="workspace-card">
          <div className="workspace-card-icon"><Clock3 size={16} /></div>
          <div>
            <strong>Persistent memory</strong>
            <span>Threads resume where you left off</span>
          </div>
        </div>
        <button className="sidebar-link" onClick={onOpenSettings}>
          <Settings2 size={17} />
          <span>Connection settings</span>
          <span className={`connection-dot${connected ? " online" : ""}`} />
        </button>
        <a className="sidebar-link" href={apiDocsUrl} target="_blank" rel="noreferrer">
          <CircleHelp size={17} />
          <span>API documentation</span>
        </a>
        <div className="account-row">
          <div className="account-avatar">R</div>
          <div className="account-label">
            <strong>Rag Agent</strong>
            <span>{connected ? "API key configured" : "Not connected"}</span>
          </div>
          <div className={`status-pill${connected ? " ready" : ""}`}>
            <span />
            {connected ? "READY" : "OFFLINE"}
          </div>
        </div>
      </div>
    </aside>
  );
}
