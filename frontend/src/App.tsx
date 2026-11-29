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
  const [sessionId] = useState<string>(() => createSessionId());
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = input.trim();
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

      if (data?.reply) {
        setMessages((prev) => [...prev, { role: 'bot', text: data.reply }]);
      }
    } catch {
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

  return (
    <main className="page">
      <h1 className="title">Triage Bot</h1>

      <div className="chatbox">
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
            placeholder="Type a message..."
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
