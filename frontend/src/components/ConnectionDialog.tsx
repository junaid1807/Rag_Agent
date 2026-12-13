import { useState, type FormEvent } from "react";
import { KeyRound, X } from "lucide-react";

interface ConnectionDialogProps {
  open: boolean;
  onClose: () => void;
  onConnect: (key: string) => void;
}

export default function ConnectionDialog({
  open,
  onClose,
  onConnect,
}: ConnectionDialogProps) {
  const [key, setKey] = useState("");

  if (!open) return null;

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const value = key.trim();
    if (!value) return;
    onConnect(value);
    setKey("");
  }

  return (
    <div className="dialog-backdrop" role="presentation">
      <section
        className="connection-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="connection-title"
      >
        <button className="icon-button dialog-close" onClick={onClose} aria-label="Close">
          <X size={18} />
        </button>
        <div className="connection-icon">
          <KeyRound size={21} />
        </div>
        <p className="eyebrow">PRIVATE WORKSPACE</p>
        <h2 id="connection-title">Connect to your agent</h2>
        <p className="dialog-copy">
          Enter your API key to connect to the backend.
        </p>
        <form onSubmit={submit}>
          <label htmlFor="api-key">API key</label>
          <input
            id="api-key"
            type="password"
            autoComplete="off"
            value={key}
            onChange={(event) => setKey(event.target.value)}
            placeholder="Paste your API key"
            autoFocus
          />
          <button className="primary-button full-width" type="submit" disabled={!key.trim()}>
            Connect
          </button>
        </form>
        <p className="security-note">
          For local development only: the key is available to this browser tab and
          is never saved to browser storage. Production needs OIDC or a server-side
          session; Google sign-in is not enabled by this API yet.
        </p>
      </section>
    </div>
  );
}
