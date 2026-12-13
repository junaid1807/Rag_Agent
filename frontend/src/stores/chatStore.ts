import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import type { ChatMessage, Conversation } from "../types";

interface ChatState {
  conversations: Conversation[];
  activeConversationId: string | null;
  createConversation: () => string;
  setActiveConversation: (id: string) => void;
  addMessage: (conversationId: string, message: ChatMessage) => void;
  resolveApprovalMessage: (conversationId: string, messageId: string) => void;
  clearConversations: () => void;
}

export const useChatStore = create<ChatState>()(
  persist(
    (set) => ({
      conversations: [],
      activeConversationId: null,
      createConversation: () => {
        const id = crypto.randomUUID();
        const conversation: Conversation = {
          id,
          title: "New chat",
          updatedAt: Date.now(),
          messages: [],
        };
        set((state) => ({
          conversations: [conversation, ...state.conversations],
          activeConversationId: id,
        }));
        return id;
      },
      setActiveConversation: (id) => set({ activeConversationId: id }),
      addMessage: (conversationId, message) =>
        set((state) => ({
          conversations: state.conversations
            .map((conversation) => {
              if (conversation.id !== conversationId) return conversation;
              const isFirstUserMessage =
                message.role === "user" &&
                !conversation.messages.some((item) => item.role === "user");
              return {
                ...conversation,
                title: isFirstUserMessage
                  ? message.content.trim().slice(0, 40) || "New chat"
                  : conversation.title,
                updatedAt: message.createdAt,
                messages: [...conversation.messages, message],
              };
            })
            .sort((a, b) => b.updatedAt - a.updatedAt),
        })),
      resolveApprovalMessage: (conversationId, messageId) =>
        set((state) => ({
          conversations: state.conversations.map((conversation) =>
            conversation.id !== conversationId
              ? conversation
              : {
                  ...conversation,
                  messages: conversation.messages.map((message) =>
                    message.id === messageId
                      ? { ...message, approvalResolved: true }
                      : message,
                  ),
                },
          ),
        })),
      clearConversations: () =>
        set({ conversations: [], activeConversationId: null }),
    }),
    {
      name: "rag-agent-conversations",
      storage: createJSONStorage(() => localStorage),
      partialize: (state) => ({
        conversations: state.conversations,
        activeConversationId: state.activeConversationId,
      }),
    },
  ),
);
