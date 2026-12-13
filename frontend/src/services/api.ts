import axios from "axios";
import { useAuthStore } from "../stores/authStore";
import type { ApprovalDecision, ChatResponse } from "../types";

const apiBaseUrl = import.meta.env.VITE_API_BASE_URL?.replace(/\/+$/, "") || "";
export const apiDocsUrl = `${apiBaseUrl || "http://localhost:8001"}/docs`;

const api = axios.create({
  baseURL: apiBaseUrl,
  timeout: 120_000,
  headers: { "Content-Type": "application/json" },
});

api.interceptors.request.use((config) => {
  const apiKey = useAuthStore.getState().apiKey;
  if (apiKey) config.headers.set("X-API-Key", apiKey);
  return config;
});

export async function sendMessage(
  message: string,
  threadId: string,
): Promise<ChatResponse> {
  const response = await api.post<ChatResponse>("/api/chat", {
    message,
    thread_id: threadId,
  });
  return response.data;
}

export async function resolveApproval(
  threadId: string,
  decisions: ApprovalDecision[],
): Promise<ChatResponse> {
  const response = await api.post<ChatResponse>("/api/chat/approve", {
    thread_id: threadId,
    decisions,
  });
  return response.data;
}

export function getApiError(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const detail: unknown = error.response?.data?.detail;
    if (typeof detail === "string") return detail;
    if (!error.response) {
      return "Could not reach the API. Check that the backend is running and the URL is correct.";
    }
    if (error.response.status === 401) {
      return "The API key was rejected. Check it and try again.";
    }
    if (error.response.status === 503) {
      return "API key authentication is not configured on the backend.";
    }
    return `The API request failed (${error.response.status}).`;
  }
  return error instanceof Error ? error.message : "An unexpected error occurred.";
}
