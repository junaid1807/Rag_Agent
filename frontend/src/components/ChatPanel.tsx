import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  ArrowDown,
  ArrowUp,
  AudioLines,
  Bot,
  Check,
  CircleHelp,
  FileSearch,
  LoaderCircle,
  Paperclip,
  Sparkles,
  UserRound,
} from "lucide-react";
import { apiDocsUrl } from "../services/api";
import type { ApprovalDecision, ChatMessage, Conversation } from "../types";
import ApprovalCard from "./ApprovalCard";

interface ChatPanelProps {
  conversation: Conversation | undefined;
  busy: boolean;
  error: string | null;
  onSend: (content: string) => void;
  onResolveApproval: (messageId: string, decisions: ApprovalDecision[]) => void;
  onDismissError: () => void;
}

const suggestions = [
  { icon: FileSearch, label: "Search my knowledge base", prompt: "What can you help me find in my knowledge base?" },
  { icon: Sparkles, label: "Summarize a topic", prompt: "Summarize the key ideas from my documents." },
  { icon: CircleHelp, label: "Explore a question", prompt: "Help me research a question about this topic." },
];

function Message({
  message,
  busy,
  onResolve,
}: {
  message: ChatMessage;
  busy: boolean;
  onResolve: (decisions: ApprovalDecision[]) => void;
}) {
  const user = message.role === "user";
  const time = new Date(message.createdAt).toLocaleTimeString([], {
    hour: "numeric",
    minute: "2-digit",
  });
  return (
    <article className={`message-row${user ? " user-message" : ""}`}>
      <div className={`message-avatar${user ? " user-avatar" : ""}`}>
        {user ? <UserRound size={16} /> : <Bot size={17} />}
      </div>
      <div className="message-main">
        <div className="message-meta">
          <strong>{user ? "You" : "Rag Agent"}</strong>
          <span>{time}</span>
          {!user && <span className="assistant-check"><Check size={11} /> AI response</span>}
        </div>
        <div className="message-content">{message.content}</div>
        {message.actions && !message.approvalResolved && (
          <ApprovalCard
            actions={message.actions}
            busy={busy}
            onResolve={(decisions) => onResolve(decisions)}
          />
        )}
        {message.actions && message.approvalResolved && (
          <p className="approval-resolved">Approval decision submitted</p>
        )}
      </div>
    </article>
  );
}

export default function ChatPanel({
  conversation,
  busy,
  error,
  onSend,
  onResolveApproval,
  onDismissError,
}: ChatPanelProps) {
  const [draft, setDraft] = useState("");
  const [showScrollTop, setShowScrollTop] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);
  const isEmpty = !conversation || conversation.messages.length === 0;
  const pendingMessage = conversation?.messages.find(
    (message) => message.actions && !message.approvalResolved,
  );

  useEffect(() => {
    if (scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
  }, [conversation?.messages.length, busy]);

  useEffect(() => {
    const element = scrollRef.current;
    if (!element) return;
    const onScroll = () => setShowScrollTop(element.scrollTop > 240);
    element.addEventListener("scroll", onScroll);
    return () => element.removeEventListener("scroll", onScroll);
  }, []);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const content = draft.trim();
    if (!content || busy || pendingMessage) return;
    setDraft("");
    onSend(content);
  }

  function useSuggestion(prompt: string) {
    if (busy) return;
    onSend(prompt);
  }

  return (
    <main className="chat-layout">
      <header className="topbar">
        <div className="breadcrumb">
          <span>Workspace</span><span className="breadcrumb-slash">/</span>
          <strong>{conversation?.title ?? "New conversation"}</strong>
        </div>
        <div className="topbar-right">
          <span className="model-badge"><span /> Groq · GPT OSS</span>
          <button className="topbar-help" title="API documentation" onClick={() => window.open(apiDocsUrl, "_blank", "noopener,noreferrer")}>
            <CircleHelp size={17} />
          </button>
        </div>
      </header>

      <div className="conversation-scroll" ref={scrollRef}>
        {isEmpty ? (
          <div className="welcome">
            <div className="welcome-orbit">
              <div className="welcome-icon"><Bot size={31} strokeWidth={1.7} /></div>
              <span className="orbit-dot dot-one" />
              <span className="orbit-dot dot-two" />
              <span className="orbit-dot dot-three" />
            </div>
            <p className="eyebrow">YOUR KNOWLEDGE, IN CONVERSATION</p>
            <h1>What are we<br /><span>looking into?</span></h1>
            <p className="welcome-description">
              Ask a question, explore your documents, or find a new direction.
              Your agent will bring the right context into the conversation.
            </p>
            <div className="suggestion-grid">
              {suggestions.map(({ icon: Icon, label, prompt }) => (
                <button key={label} className="suggestion-card" onClick={() => useSuggestion(prompt)}>
                  <span><Icon size={16} /></span>
                  <strong>{label}</strong>
                  <ArrowUp size={14} className="suggestion-arrow" />
                </button>
              ))}
            </div>
            <div className="welcome-footnote">
              <span className="privacy-lock"><Check size={12} /></span>
              Threads are scoped to the API identity you connect with
            </div>
          </div>
        ) : (
          <div className="message-list">
            {conversation?.messages.map((message) => (
              <Message
                key={message.id}
                message={message}
                busy={busy}
                onResolve={(decisions) => onResolveApproval(message.id, decisions)}
              />
            ))}
            {busy && (
              <div className="thinking-row">
                <div className="message-avatar"><Bot size={17} /></div>
                <div className="thinking-indicator"><LoaderCircle className="spin" size={17} /> Thinking through your question…</div>
              </div>
            )}
          </div>
        )}
      </div>
      {showScrollTop && (
        <button className="scroll-bottom" onClick={() => scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" })} aria-label="Scroll to latest message">
          <ArrowDown size={17} />
        </button>
      )}
      <div className="composer-wrap">
        {error && (
          <div className="error-banner" role="alert">
            <span>{error}</span><button onClick={onDismissError} aria-label="Dismiss error">×</button>
          </div>
        )}
        <form className="composer" onSubmit={submit}>
          <textarea
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                event.currentTarget.form?.requestSubmit();
              }
            }}
            placeholder={pendingMessage ? "Resolve the pending approval to continue…" : "Ask anything about your knowledge base…"}
            aria-label="Message"
            rows={1}
            disabled={busy || Boolean(pendingMessage)}
          />
          <div className="composer-footer">
            <div className="composer-tools">
              <button type="button" className="composer-tool" title="Attach files (coming soon)" disabled>
                <Paperclip size={16} />
              </button>
              <span className="composer-divider" />
              <span className="composer-hint">Grounded in your knowledge base</span>
            </div>
            <div className="composer-actions">
              <button type="button" className="composer-tool voice-button" title="Voice input (coming soon)" disabled>
                <AudioLines size={17} />
              </button>
              <button className="send-button" type="submit" disabled={!draft.trim() || busy || Boolean(pendingMessage)} aria-label="Send message">
                {busy ? <LoaderCircle className="spin" size={17} /> : <ArrowUp size={18} />}
              </button>
            </div>
          </div>
        </form>
        <p className="composer-disclaimer">
          Answers are generated by AI and may contain errors. Verify important information.
        </p>
      </div>
    </main>
  );
}
