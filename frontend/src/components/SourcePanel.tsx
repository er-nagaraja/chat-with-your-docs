'use client';

import { useEffect, useRef } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  FileSearch,
  Highlighter,
  Loader2,
} from 'lucide-react';
import type { Citation, DocumentContent } from '@/types/chat';

interface SourcePanelProps {
  document: DocumentContent | null;
  isLoading: boolean;
  error: string | null;
  activeCitation: Citation | null;
  messageCitations: Citation[];
  onSelectCitation: (citation: Citation, allCitations: Citation[]) => void;
}

export function SourcePanel({
  document,
  isLoading,
  error,
  activeCitation,
  messageCitations,
  onSelectCitation,
}: SourcePanelProps) {
  const highlightedLineRef = useRef<HTMLDivElement | null>(null);

  const highlightStart =
    activeCitation && document && activeCitation.documentId === document.id
      ? activeCitation.lineStart
      : null;
  const highlightEnd =
    activeCitation && document && activeCitation.documentId === document.id
      ? activeCitation.lineEnd
      : null;

  useEffect(() => {
    if (highlightStart !== null && highlightedLineRef.current) {
      highlightedLineRef.current.scrollIntoView({
        behavior: 'smooth',
        block: 'center',
      });
    }
  }, [highlightStart, highlightEnd, document?.id]);

  const currentCitationIdx = activeCitation
    ? messageCitations.findIndex(
        (c) =>
          c.chunkId === activeCitation.chunkId && c.index === activeCitation.index
      )
    : -1;

  const handleCycleCitation = (delta: number) => {
    if (messageCitations.length === 0) return;
    const nextIndex =
      (currentCitationIdx + delta + messageCitations.length) %
      messageCitations.length;
    onSelectCitation(messageCitations[nextIndex], messageCitations);
  };

  const lines = document ? document.content.split('\n') : [];

  return (
    <aside className="flex h-full flex-col border-l border-slate-200 bg-white">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3">
        <div className="min-w-0">
          <h2 className="text-sm font-semibold text-slate-900">
            3. Answer in Document
          </h2>
          <p className="truncate text-xs text-slate-500">
            {document ? document.name : 'Source preview & highlighted evidence'}
          </p>
        </div>

        {messageCitations.length > 1 && currentCitationIdx >= 0 && (
          <div className="flex items-center gap-1">
            <button
              type="button"
              aria-label="Previous citation"
              onClick={() => handleCycleCitation(-1)}
              className="rounded border border-slate-200 p-1 text-slate-600 hover:bg-slate-50"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <span className="px-1 text-[11px] font-medium text-slate-600">
              {currentCitationIdx + 1}/{messageCitations.length}
            </span>
            <button
              type="button"
              aria-label="Next citation"
              onClick={() => handleCycleCitation(1)}
              className="rounded border border-slate-200 p-1 text-slate-600 hover:bg-slate-50"
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
      </div>

      {/* Active Citation Evidence Card */}
      {activeCitation && document && activeCitation.documentId === document.id && (
        <div className="border-b border-amber-200 bg-amber-50/80 px-4 py-2.5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-amber-900">
              <Highlighter className="h-3.5 w-3.5 text-amber-600" />
              <span>Cited Passage [{activeCitation.index}]</span>
            </div>
            <span className="rounded bg-amber-200/70 px-1.5 py-0.5 text-[11px] font-medium text-amber-900">
              {activeCitation.pageNumber
                ? `Page ${activeCitation.pageNumber} · Lines ${activeCitation.lineStart}-${activeCitation.lineEnd}`
                : `Lines ${activeCitation.lineStart}-${activeCitation.lineEnd}`}
            </span>
          </div>
          <p className="mt-1 line-clamp-2 text-[11px] leading-relaxed text-amber-800">
            {activeCitation.snippet}
          </p>
        </div>
      )}

      {/* Document Content Body */}
      <div className="flex-1 overflow-y-auto bg-slate-50/40 p-3 font-mono text-xs">
        {isLoading ? (
          <div className="flex h-full items-center justify-center gap-2 text-slate-500">
            <Loader2 className="h-4 w-4 animate-spin text-blue-600" />
            <span className="font-sans text-xs">Fetching document from backend...</span>
          </div>
        ) : error ? (
          <div className="rounded-xl border border-red-200 bg-red-50 p-3 font-sans text-xs text-red-700">
            {error}
          </div>
        ) : !document ? (
          <div className="flex h-full flex-col items-center justify-center px-6 text-center font-sans">
            <FileSearch className="mb-2 h-8 w-8 text-slate-300" />
            <p className="text-xs font-medium text-slate-600">
              No document inspected
            </p>
            <p className="mt-1 text-[11px] text-slate-400">
              Select a document on the left or click a citation badge in chat to view
              the exact highlighted passage from the backend.
            </p>
          </div>
        ) : (
          <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
            {lines.map((lineText, idx) => {
              const lineNumber = idx + 1;
              const isHighlighted =
                highlightStart !== null &&
                highlightEnd !== null &&
                lineNumber >= highlightStart &&
                lineNumber <= highlightEnd;
              const isFirstHighlighted =
                highlightStart !== null && lineNumber === highlightStart;

              return (
                <div
                  key={lineNumber}
                  ref={isFirstHighlighted ? highlightedLineRef : undefined}
                  className={`flex border-b border-slate-100/70 last:border-b-0 ${
                    isHighlighted
                      ? 'border-l-4 border-l-amber-500 bg-amber-100/70'
                      : 'hover:bg-slate-50'
                  }`}
                >
                  <span
                    className={`w-11 shrink-0 select-none border-r px-2 py-0.5 text-right text-[11px] ${
                      isHighlighted
                        ? 'border-amber-200 bg-amber-200/50 font-semibold text-amber-900'
                        : 'border-slate-100 bg-slate-50/70 text-slate-400'
                    }`}
                  >
                    {lineNumber}
                  </span>
                  <span
                    className={`flex-1 whitespace-pre-wrap break-words px-3 py-0.5 leading-relaxed ${
                      isHighlighted ? 'font-medium text-slate-950' : 'text-slate-700'
                    }`}
                  >
                    {lineText || ' '}
                  </span>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </aside>
  );
}
