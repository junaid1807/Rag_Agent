import { useState } from "react";
import { MessageSquarePlus } from "lucide-react";
import ChatPanel from "./components/ChatPanel";
import ConnectionDialog from "./components/ConnectionDialog";
import Sidebar from "./components/Sidebar";
import { getApiError, resolveApproval, sendMessage } from "./services/api";
import { useAuthStore } from "./stores/authStore";
import { useChatStore } from "./stores/chatStore";
import type { ApprovalDecision, ChatMessage } from "./types";

function newMessage(
  role: ChatMessage["role"],
  content: string,
  extra: Pick<ChatMessage, "actions"> = {},
): ChatMessage {
  return {
    id: crypto.randomUUID(),
    role,
    content,
    createdAt: Date.now(),
    ...extra,
  };
}

export default function App() {
  const conversations = useChatStore((state) => state.conversations);
  const activeConversationId = useChatStore((state) => state.activeConversationId);
  const createConversation = useChatStore((state) => state.createConversation);
  const setActiveConversation = useChatStore((state) => state.setActiveConversation);
  const addMessage = useChatStore((state) => state.addMessage);
  const resolveApprovalMessage = useChatStore((state) => state.resolveApprovalMessage);
  const clearConversations = useChatStore((state) => state.clearConversations);
  const apiKey = useAuthStore((state) => state.apiKey);
  const setApiKey = useAuthStore((state) => state.setApiKey);
  const clearApiKey = useAuthStore((state) => state.clearApiKey);
  const [dialogOpen, setDialogOpen] = useState(!apiKey);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const activeConversation = conversations.find(
    (conversation) => conversation.id === activeConversationId,
  );

  async function submitMessage(content: string) {
    if (!apiKey) {
      setDialogOpen(true);
      return;
    }
    const threadId = activeConversationId ?? createConversation();
    addMessage(threadId, newMessage("user", content));
    setBusy(true);
    setError(null);
    try {
      const response = await sendMessage(content, threadId);
      if (response.status === "approval_required") {
        addMessage(
          threadId,
          newMessage(
            "assistant",
            "Before I continue, please review this tool request.",
            { actions: response.actions },
          ),
        );
      } else {
        addMessage(threadId, newMessage("assistant", response.answer));
      }
    } catch (requestError) {
      setError(getApiError(requestError));
    } finally {
      setBusy(false);
    }
  }

  async function resolvePendingApproval(
    messageId: string,
    decisions: ApprovalDecision[],
  ) {
    const threadId = activeConversationId;
    if (!threadId || !apiKey) return;
    const approvalMessage = activeConversation?.messages.find(
      (message) => message.id === messageId && message.actions,
    );
    if (!approvalMessage) return;
    setBusy(true);
    setError(null);
    try {
      const response = await resolveApproval(threadId, decisions);
      resolveApprovalMessage(threadId, messageId);
      if (response.status === "approval_required") {
        addMessage(
          threadId,
          newMessage(
            "assistant",
            "Another tool request needs your review.",
            { actions: response.actions },
          ),
        );
      } else {
        addMessage(threadId, newMessage("assistant", response.answer));
      }
    } catch (requestError) {
      setError(getApiError(requestError));
    } finally {
      setBusy(false);
    }
  }

  function handleNewChat() {
    createConversation();
    setError(null);
  }

  function connect(key: string) {
    setApiKey(key);
    setDialogOpen(false);
    setError(null);
  }

  function disconnect() {
    clearApiKey();
    setDialogOpen(true);
  }

  function clearHistory() {
    if (window.confirm("Clear all locally saved conversation history?")) {
      clearConversations();
      setError(null);
    }
  }

  return (
    <div className="app-shell">
      <Sidebar
        conversations={conversations}
        activeConversationId={activeConversationId}
        connected={Boolean(apiKey)}
        onNewChat={handleNewChat}
        onSelectConversation={(id) => {
          setActiveConversation(id);
          setError(null);
        }}
        onOpenSettings={() => {
          if (apiKey) disconnect();
          else setDialogOpen(true);
        }}
        onClearHistory={clearHistory}
      />
      <ChatPanel
        conversation={activeConversation}
        busy={busy}
        error={error}
        onSend={submitMessage}
        onResolveApproval={resolvePendingApproval}
        onDismissError={() => setError(null)}
      />
      {!activeConversation && conversations.length > 0 && (
        <button className="floating-new-chat" onClick={handleNewChat} aria-label="Create a conversation">
          <MessageSquarePlus size={18} />
        </button>
      )}
      <ConnectionDialog
        open={dialogOpen}
        onClose={() => setDialogOpen(false)}
        onConnect={connect}
      />
    </div>
  );
}
