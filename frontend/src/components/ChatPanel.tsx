'use client';

import { Fragment, useCallback, useEffect, useRef, useState } from 'react';
import { useChat } from '@ai-sdk/react';
import { DefaultChatTransport } from 'ai';
import {
  AlertTriangle,
  BookOpen,
  Bot,
  History,
  Loader2,
  MessageSquare,
  RotateCcw,
  Send,
  ShieldCheck,
  Sparkles,
  Trash2,
  User,
} from 'lucide-react';
import type {
  Citation,
  ConversationMessageItem,
  ConversationSummary,
  DiagnosticsInfo,
  DocChatUIMessage,
} from '@/types/chat';

interface ChatPanelProps {
  sessionReady: boolean;
  selectedDocumentIds: string[];
  selectedDocumentCount: number;
  activeCitation: Citation | null;
  onSelectCitation: (citation: Citation, allMessageCitations: Citation[]) => void;
  onModelDetected?: (modelLabel: string) => void;
}

const STARTER_PROMPTS = [
  'Summarize the key points in the selected documents.',
  'What are the main findings or requirements mentioned?',
  'List any important numbers, dates, or action items.',
];

function extractCitationsFromMessage(message: DocChatUIMessage): Citation[] {
  const citations: Citation[] = [];
  for (const part of message.parts) {
    if (part.type === 'data-citations' && Array.isArray(part.data)) {
      citations.push(...part.data);
    }
  }
  return citations;
}

function extractDiagnosticsFromMessage(
  message: DocChatUIMessage
): DiagnosticsInfo | null {
  for (const part of message.parts) {
    if (part.type === 'data-diagnostics' && part.data) {
      return part.data;
    }
  }
  return null;
}

function RenderTextWithCitations({
  text,
  citations,
  activeCitation,
  onSelectCitation,
}: {
  text: string;
  citations: Citation[];
  activeCitation: Citation | null;
  onSelectCitation: (citation: Citation, allCitations: Citation[]) => void;
}) {
  const segments = text.split(/(\[\d+(?:\s*,\s*\d+)*\])/g);

  return (
    <span className="whitespace-pre-wrap">
      {segments.map((segment, idx) => {
        const match = segment.match(/^\[(\d+(?:\s*,\s*\d+)*)\]$/);
        if (match) {
          const nums = match[1].split(',').map((s) => Number(s.trim()));
          const matchedCitations = nums
            .map((num) => citations.find((c) => c.index === num))
            .filter((c): c is Citation => Boolean(c));

          if (matchedCitations.length > 0) {
            return (
              <Fragment key={idx}>
                {matchedCitations.map((found) => {
                  const isActive =
                    activeCitation?.chunkId === found.chunkId &&
                    activeCitation?.index === found.index;
                  const loc = found.pageNumber
                    ? `Page ${found.pageNumber}, Lines ${found.lineStart}-${found.lineEnd}`
                    : `Lines ${found.lineStart}-${found.lineEnd}`;
                  return (
                    <button
                      key={`${idx}-${found.index}`}
                      type="button"
                      onClick={() => onSelectCitation(found, citations)}
                      title={`View ${found.documentName} (${loc})`}
                      className={`mx-0.5 inline-flex items-center rounded px-1.5 py-0.5 text-[11px] font-semibold transition ${
                        isActive
                          ? 'bg-amber-500 text-white shadow-sm'
                          : 'bg-blue-100 text-blue-800 hover:bg-blue-200'
                      }`}
                    >
                      [{found.index}]
                    </button>
                  );
                })}
              </Fragment>
            );
          }
        }
        return <Fragment key={idx}>{segment}</Fragment>;
      })}
    </span>
  );
}

export function ChatPanel({
  sessionReady,
  selectedDocumentIds,
  selectedDocumentCount,
  activeCitation,
  onSelectCitation,
  onModelDetected,
}: ChatPanelProps) {
  const [input, setInput] = useState('');
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [loadingHistory, setLoadingHistory] = useState(false);

  const selectedIdsRef = useRef<string[]>(selectedDocumentIds);
  useEffect(() => {
    selectedIdsRef.current = selectedDocumentIds;
  }, [selectedDocumentIds]);

  const activeConversationIdRef = useRef<string | null>(activeConversationId);
  useEffect(() => {
    activeConversationIdRef.current = activeConversationId;
  }, [activeConversationId]);

  const bottomRef = useRef<HTMLDivElement | null>(null);
  const lastAutoHighlightedMsgId = useRef<string | null>(null);

  const fetchConversations = useCallback(async () => {
    try {
      const res = await fetch('/api/conversations');
      if (!res.ok) return;
      const data = (await res.json()) as { conversations?: ConversationSummary[] };
      if (Array.isArray(data.conversations)) {
        setConversations(data.conversations);
      }
    } catch {
      // Ignore transient errors when backend is offline
    }
  }, []);

  useEffect(() => {
    if (sessionReady) {
      void fetchConversations();
    }
  }, [sessionReady, fetchConversations]);

  const [transport] = useState(
    () =>
      new DefaultChatTransport({
        api: '/api/chat',
        body: () => ({
          documentIds: selectedIdsRef.current,
          conversationId: activeConversationIdRef.current,
        }),
      })
  );

  const { messages, sendMessage, setMessages, status, error } = useChat<DocChatUIMessage>({
    transport,
    onData: (dataPart) => {
      if (dataPart.type === 'data-mode' && onModelDetected && dataPart.data?.modelLabel) {
        onModelDetected(dataPart.data.modelLabel);
      }
      if (dataPart.type === 'data-conversation' && dataPart.data?.conversationId) {
        setActiveConversationId(dataPart.data.conversationId);
        activeConversationIdRef.current = dataPart.data.conversationId;
      }
    },
    onFinish: () => {
      void fetchConversations();
    },
  });

  const handleLoadConversation = async (id: string) => {
    setLoadingHistory(true);
    try {
      const res = await fetch(`/api/conversations/${encodeURIComponent(id)}`);
      if (!res.ok) return;
      const data = (await res.json()) as {
        conversation?: ConversationSummary;
        messages?: ConversationMessageItem[];
      };
      const restored: DocChatUIMessage[] = (data.messages || []).map((m) => {
        const parts: DocChatUIMessage['parts'] = [{ type: 'text', text: m.text }];
        if (m.mode) {
          parts.push({ type: 'data-mode', id: `${m.id}-mode`, data: m.mode });
        }
        if (m.citations && m.citations.length > 0) {
          parts.push({
            type: 'data-citations',
            id: `${m.id}-citations`,
            data: m.citations,
          });
        }
        if (m.diagnostics) {
          parts.push({
            type: 'data-diagnostics',
            id: `${m.id}-diagnostics`,
            data: m.diagnostics,
          });
        }
        return {
          id: m.id,
          role: m.role,
          parts,
        };
      });
      lastAutoHighlightedMsgId.current = null;
      setActiveConversationId(id);
      activeConversationIdRef.current = id;
      setMessages(restored);
      setHistoryOpen(false);
    } finally {
      setLoadingHistory(false);
    }
  };

  const handleDeleteConversation = async (
    event: React.MouseEvent,
    id: string
  ) => {
    event.stopPropagation();
    const res = await fetch(`/api/conversations/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    });
    if (!res.ok) return;
    setConversations((prev) => prev.filter((c) => c.id !== id));
    if (activeConversationId === id) {
      setActiveConversationId(null);
      activeConversationIdRef.current = null;
      setMessages([]);
      lastAutoHighlightedMsgId.current = null;
    }
  };

  const isBusy = status === 'submitted' || status === 'streaming';

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, status]);

  useEffect(() => {
    const lastAssistant = [...messages]
      .reverse()
      .find((m) => m.role === 'assistant');
    if (!lastAssistant) return;

    const citations = extractCitationsFromMessage(lastAssistant);
    if (
      citations.length > 0 &&
      lastAutoHighlightedMsgId.current !== lastAssistant.id
    ) {
      lastAutoHighlightedMsgId.current = lastAssistant.id;
      onSelectCitation(citations[0], citations);
    }
  }, [messages, onSelectCitation]);

  const handleSend = async (textToSend: string) => {
    const trimmed = textToSend.trim();
    if (!trimmed || isBusy) return;
    setInput('');
    await sendMessage({ text: trimmed });
  };

  return (
    <section className="flex h-full min-w-0 flex-col bg-slate-50/50">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">2. AI Agent Chat</h2>
          <p className="text-xs text-slate-500">
            {selectedDocumentCount > 0
              ? `Grounded across ${selectedDocumentCount} selected document${
                  selectedDocumentCount === 1 ? '' : 's'
                }`
              : 'Select at least one ready document on the left'}
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => {
              const next = !historyOpen;
              setHistoryOpen(next);
              if (next) void fetchConversations();
            }}
            className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
              historyOpen
                ? 'border-blue-300 bg-blue-50 text-blue-700'
                : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
            }`}
          >
            <History className="h-3.5 w-3.5" />
            History ({conversations.length})
          </button>

          {(messages.length > 0 || activeConversationId) && (
            <button
              type="button"
              onClick={() => {
                setActiveConversationId(null);
                activeConversationIdRef.current = null;
                setMessages([]);
                lastAutoHighlightedMsgId.current = null;
                setHistoryOpen(false);
              }}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              New Chat
            </button>
          )}
        </div>
      </div>

      {/* Collapsible Conversation History Drawer */}
      {historyOpen && (
        <div className="max-h-60 overflow-y-auto border-b border-slate-200 bg-slate-50/90 px-4 py-2.5">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
              Previous Conversations
            </span>
            {loadingHistory && (
              <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-600" />
            )}
          </div>

          {conversations.length === 0 ? (
            <p className="py-2 text-xs text-slate-500">
              No previous conversations in this session yet.
            </p>
          ) : (
            <ul className="space-y-1.5">
              {conversations.map((conv) => {
                const isActive = conv.id === activeConversationId;
                return (
                  <li
                    key={conv.id}
                    onClick={() => void handleLoadConversation(conv.id)}
                    className={`group flex cursor-pointer items-center justify-between gap-2 rounded-lg border px-3 py-2 text-xs transition ${
                      isActive
                        ? 'border-blue-300 bg-blue-50 text-blue-900'
                        : 'border-slate-200 bg-white text-slate-700 hover:border-blue-200 hover:bg-blue-50/40'
                    }`}
                  >
                    <div className="flex min-w-0 items-center gap-2">
                      <MessageSquare className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                      <div className="min-w-0">
                        <p className="truncate font-medium">{conv.title}</p>
                        <p className="text-[10px] text-slate-400">
                          {conv.messageCount} msgs ·{' '}
                          {new Date(conv.updatedAt).toLocaleString()}
                        </p>
                      </div>
                    </div>
                    <button
                      type="button"
                      aria-label={`Delete conversation ${conv.title}`}
                      onClick={(e) => void handleDeleteConversation(e, conv.id)}
                      className="shrink-0 rounded p-1 text-slate-400 opacity-70 hover:bg-red-50 hover:text-red-600 group-hover:opacity-100"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      )}

      {/* Messages */}
      <div className="flex-1 overflow-y-auto px-4 py-4">
        {messages.length === 0 ? (
          <div className="mx-auto flex h-full max-w-lg flex-col items-center justify-center text-center">
            <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-2xl bg-blue-600 text-white shadow-sm">
              <Bot className="h-6 w-6" />
            </div>
            <h3 className="text-base font-semibold text-slate-900">
              Ask questions about your documents
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-500">
              Questions are sent to the backend AI pipeline and streamed back with
              clickable citations pointing to the exact source passage.
            </p>

            <div className="mt-5 flex w-full flex-col gap-2">
              {STARTER_PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  onClick={() => handleSend(prompt)}
                  className="flex items-center justify-between rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-left text-xs font-medium text-slate-700 shadow-sm transition hover:border-blue-300 hover:bg-blue-50/40"
                >
                  <span>{prompt}</span>
                  <Sparkles className="h-3.5 w-3.5 shrink-0 text-blue-500" />
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="space-y-4">
            {messages.map((message, msgIdx) => {
              const isUser = message.role === 'user';
              const msgCitations = isUser ? [] : extractCitationsFromMessage(message);
              const msgDiagnostics = isUser
                ? null
                : extractDiagnosticsFromMessage(message);
              const hasText = message.parts.some(
                (part) => part.type === 'text' && part.text.trim().length > 0
              );
              const isLastMessage = msgIdx === messages.length - 1;

              return (
                <div
                  key={message.id}
                  className={`flex gap-3 ${isUser ? 'justify-end' : 'justify-start'}`}
                >
                  {!isUser && (
                    <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-blue-600 text-white">
                      <Bot className="h-4 w-4" />
                    </div>
                  )}

                  <div
                    className={`max-w-[85%] rounded-2xl px-4 py-3 text-sm leading-relaxed shadow-sm ${
                      isUser
                        ? 'bg-slate-900 text-white'
                        : 'border border-slate-200 bg-white text-slate-800'
                    }`}
                  >
                    {!isUser && !hasText ? (
                      <div className="flex items-center gap-2 text-xs text-slate-500">
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-600" />
                        <span>
                          {isBusy && isLastMessage
                            ? 'Searching documents, generating, and verifying answer...'
                            : 'Preparing response...'}
                        </span>
                      </div>
                    ) : (
                      message.parts.map((part, idx) => {
                        if (part.type === 'text') {
                          return isUser ? (
                            <span key={idx} className="whitespace-pre-wrap">
                              {part.text}
                            </span>
                          ) : (
                            <RenderTextWithCitations
                              key={idx}
                              text={part.text}
                              citations={msgCitations}
                              activeCitation={activeCitation}
                              onSelectCitation={onSelectCitation}
                            />
                          );
                        }
                        return null;
                      })
                    )}

                    {!isUser && msgCitations.length > 0 && (
                      <div className="mt-3 border-t border-slate-100 pt-2.5">
                        <div className="mb-1.5 flex items-center gap-1 text-[11px] font-semibold uppercase tracking-wide text-slate-400">
                          <BookOpen className="h-3 w-3" />
                          Sources Used ({msgCitations.length})
                        </div>
                        <div className="flex flex-wrap gap-1.5">
                          {msgCitations.map((citation) => {
                            const isActive =
                              activeCitation?.chunkId === citation.chunkId &&
                              activeCitation?.index === citation.index;
                            const loc = citation.pageNumber
                              ? `p.${citation.pageNumber} · L${citation.lineStart}-${citation.lineEnd}`
                              : `L${citation.lineStart}-${citation.lineEnd}`;

                            return (
                              <button
                                key={`${citation.chunkId}-${citation.index}`}
                                type="button"
                                onClick={() => onSelectCitation(citation, msgCitations)}
                                className={`inline-flex items-center gap-1.5 rounded-lg border px-2 py-1 text-[11px] font-medium transition ${
                                  isActive
                                    ? 'border-amber-400 bg-amber-50 text-amber-900 shadow-sm'
                                    : 'border-slate-200 bg-slate-50 text-slate-700 hover:border-blue-300 hover:bg-blue-50'
                                }`}
                              >
                                <span
                                  className={`inline-flex h-4 w-4 items-center justify-center rounded text-[10px] font-bold ${
                                    isActive
                                      ? 'bg-amber-500 text-white'
                                      : 'bg-blue-600 text-white'
                                  }`}
                                >
                                  {citation.index}
                                </span>
                                <span className="max-w-[140px] truncate">
                                  {citation.documentName}
                                </span>
                                <span className="text-slate-400">{loc}</span>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    {!isUser && msgDiagnostics && (
                      <div className="mt-2.5 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-2 text-[11px] text-slate-500">
                        <span
                          className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-medium ${
                            msgDiagnostics.verificationPassed
                              ? 'bg-emerald-50 text-emerald-700'
                              : 'bg-amber-50 text-amber-800'
                          }`}
                        >
                          {msgDiagnostics.verificationPassed ? (
                            <ShieldCheck className="h-3 w-3" />
                          ) : (
                            <AlertTriangle className="h-3 w-3" />
                          )}
                          {msgDiagnostics.verificationPassed
                            ? 'Citations Verified'
                            : 'Verification Warning'}
                        </span>
                        <span>{msgDiagnostics.strategy}</span>
                        <span>·</span>
                        <span>{msgDiagnostics.totalMs} ms</span>
                        {msgDiagnostics.guardVerdicts &&
                          msgDiagnostics.guardVerdicts.length > 0 && (
                            <>
                              <span>·</span>
                              <span
                                title={msgDiagnostics.guardVerdicts
                                  .map(
                                    (g) =>
                                      `[${g.stage}] ${g.guardName}: ${g.safetyLevel}${
                                        g.reason ? ` (${g.reason})` : ''
                                      }`
                                  )
                                  .join('\n')}
                              >
                                {
                                  msgDiagnostics.guardVerdicts.filter((g) => g.passed)
                                    .length
                                }
                                /{msgDiagnostics.guardVerdicts.length} guards passed
                              </span>
                            </>
                          )}
                        {msgDiagnostics.warnings.length > 0 && (
                          <div className="mt-1 w-full rounded-lg border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-[11px] text-amber-900">
                            {msgDiagnostics.warnings.join(' ')}
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  {isUser && (
                    <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-slate-200 text-slate-700">
                      <User className="h-4 w-4" />
                    </div>
                  )}
                </div>
              );
            })}

            {isBusy && messages[messages.length - 1]?.role === 'user' && (
              <div className="flex justify-start gap-3">
                <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-blue-600 text-white">
                  <Bot className="h-4 w-4" />
                </div>
                <div className="max-w-[85%] rounded-2xl border border-slate-200 bg-white px-4 py-3 text-sm leading-relaxed text-slate-800 shadow-sm">
                  <div className="flex items-center gap-2 text-xs text-slate-500">
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-600" />
                    <span>Searching documents, generating, and verifying answer...</span>
                  </div>
                </div>
              </div>
            )}

            {error && (
              <div className="rounded-xl border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
                {error.message || 'An error occurred while communicating with the backend.'}
              </div>
            )}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      {/* Composer */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          handleSend(input);
        }}
        className="border-t border-slate-200 bg-white p-3"
      >
        <div className="flex items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 focus-within:border-blue-500 focus-within:bg-white focus-within:ring-2 focus-within:ring-blue-100">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder={
              selectedDocumentCount > 0
                ? 'Ask a question about the selected documents...'
                : 'Select or upload a document first...'
            }
            disabled={isBusy}
            className="flex-1 bg-transparent text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none"
          />
          <button
            type="submit"
            disabled={isBusy || !input.trim()}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-blue-600 px-3 text-xs font-semibold text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Send className="h-3.5 w-3.5" />
            Ask
          </button>
        </div>
      </form>
    </section>
  );
}
