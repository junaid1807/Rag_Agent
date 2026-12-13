import { create } from "zustand";

interface AuthState {
  apiKey: string | null;
  setApiKey: (apiKey: string) => void;
  clearApiKey: () => void;
}

export const useAuthStore = create<AuthState>((set) => ({
  apiKey: null,
  setApiKey: (apiKey) => set({ apiKey }),
  clearApiKey: () => set({ apiKey: null }),
}));
