export interface ToolAction {
  tool: string;
  arguments: Record<string, unknown>;
}

export interface ApprovalDecision {
  type: "approve" | "edit" | "reject";
  query?: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt: number;
  actions?: ToolAction[];
  approvalResolved?: boolean;
}

export interface Conversation {
  id: string;
  title: string;
  updatedAt: number;
  messages: ChatMessage[];
}

export type ChatResponse =
  | { status: "completed"; thread_id: string; answer: string }
  | { status: "approval_required"; thread_id: string; actions: ToolAction[] };
