import { useEffect, useRef, useState, type FormEvent } from 'react';

type ChatMessage = {
  role: 'user' | 'bot';
  text: string;
};

type ChatApiResponse = {
  session_id: string;
  reply: string;
  cleared?: boolean;
};

type PublicConfigResponse = {
  classifier_ready: boolean;
  classifier_message: string;
  disclaimer: string;
  urgency_levels: string[];
  commands: string[];
};

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ?? '';

function createSessionId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `session-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

export default function App() {
  const [input, setInput] = useState('');
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isSending, setIsSending] = useState(false);
  const [config, setConfig] = useState<PublicConfigResponse | null>(null);
  const [backendReachable, setBackendReachable] = useState(true);
  const [sessionId] = useState<string>(() => createSessionId());
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    fetch(`${API_BASE_URL}/api/config`)
      .then((res) => (res.ok ? res.json() : Promise.reject()))
      .then((data: PublicConfigResponse) => {
        if (!active) return;
        setConfig(data);
        setBackendReachable(true);
      })
      .catch(() => {
        if (!active) return;
        setBackendReachable(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const sendMessage = async (text: string) => {
    const trimmed = text.trim();
    if (!trimmed || isSending) return;

    const isClearCommand = trimmed.toLowerCase() === '/clear';
    setInput('');
    setIsSending(true);

    if (isClearCommand) {
      setMessages([]);
    } else {
      setMessages((prev) => [...prev, { role: 'user', text: trimmed }]);
    }

    try {
      const response = await fetch(`${API_BASE_URL}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId, message: trimmed }),
      });

      const data = (await response.json().catch(() => null)) as
        | (ChatApiResponse & { error?: string })
        | null;

      if (!response.ok) {
        const errorText =
          data?.error || 'The triage backend returned an error. Please try again.';
        setMessages((prev) => [...prev, { role: 'bot', text: errorText }]);
        return;
      }

      setBackendReachable(true);
      if (data?.reply) {
        setMessages((prev) => [...prev, { role: 'bot', text: data.reply }]);
      }
    } catch {
      setBackendReachable(false);
      setMessages((prev) => [
        ...prev,
        {
          role: 'bot',
          text: 'Unable to reach the triage backend. Make sure the FastAPI server is running.',
        },
      ]);
    } finally {
      setIsSending(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void sendMessage(input);
  };

  const statusNotice = !backendReachable
    ? 'The triage service is currently unreachable.'
    : config && !config.classifier_ready
      ? config.classifier_message
      : null;

  return (
    <main className="page">
      <h1 className="title">Triage Bot</h1>

      <div className="chatbox">
        {(statusNotice || messages.length > 0) && (
          <div className="chatbox-bar">
            {statusNotice ? <span className="status-note">{statusNotice}</span> : <span />}
            {messages.length > 0 && (
              <button
                type="button"
                className="clear-btn"
                onClick={() => void sendMessage('/clear')}
                disabled={isSending}
              >
                Start over
              </button>
            )}
          </div>
        )}

        {messages.length > 0 && (
          <div className="messages">
            {messages.map((msg, index) => (
              <div key={index} className={`message ${msg.role}`}>
                {msg.text}
              </div>
            ))}
            <div ref={messagesEndRef} />
          </div>
        )}

        <form className="input-row" onSubmit={handleSubmit}>
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Describe your main symptom..."
            disabled={isSending}
            autoFocus
          />
          <button type="submit" disabled={isSending}>
            {isSending ? '...' : 'Send'}
          </button>
        </form>
      </div>
    </main>
  );
}
