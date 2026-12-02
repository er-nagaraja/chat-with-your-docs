'use client';

import Link from 'next/link';
import { useCallback, useEffect, useState } from 'react';
import { Activity, FileText, Layers, Server, ServerOff } from 'lucide-react';
import { ChatPanel } from '@/components/ChatPanel';
import { DocumentPanel } from '@/components/DocumentPanel';
import { SourcePanel } from '@/components/SourcePanel';
import type {
  BackendStatusInfo,
  Citation,
  DocumentContent,
  DocumentSummary,
} from '@/types/chat';

type MobileTab = 'documents' | 'chat' | 'source';

export default function WorkspacePage() {
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [activeDoc, setActiveDoc] = useState<DocumentContent | null>(null);
  const [isLoadingDoc, setIsLoadingDoc] = useState(false);
  const [docLoadError, setDocLoadError] = useState<string | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [messageCitations, setMessageCitations] = useState<Citation[]>([]);
  const [backendStatus, setBackendStatus] = useState<BackendStatusInfo>({
    connected: false,
    detail: 'Checking backend...',
  });
  const [sessionReady, setSessionReady] = useState(false);
  const [mobileTab, setMobileTab] = useState<MobileTab>('chat');

  const fetchDocumentContent = useCallback(async (id: string) => {
    setIsLoadingDoc(true);
    setDocLoadError(null);
    try {
      const res = await fetch(`/api/documents/${encodeURIComponent(id)}/content`);
      const data = (await res.json()) as {
        document?: DocumentContent;
        error?: string;
      };
      if (!res.ok) {
        setDocLoadError(data.error || 'Failed to load document from backend.');
        return;
      }
      if (data.document) {
        setActiveDoc(data.document);
      }
    } catch {
      setDocLoadError('Unable to reach backend to load document content.');
    } finally {
      setIsLoadingDoc(false);
    }
  }, []);

  const refreshDocuments = useCallback(
    async (selectNewIds?: string[]) => {
      try {
        const res = await fetch('/api/documents');
        const data = (await res.json()) as {
          documents?: DocumentSummary[];
          error?: string;
        };
        if (!res.ok) {
          if (res.status !== 503 && data.error) {
            setUploadError(data.error);
          }
          return;
        }

        const list = data.documents || [];
        setDocuments(list);

        if (selectNewIds && selectNewIds.length > 0) {
          setSelectedIds((prev) => Array.from(new Set([...prev, ...selectNewIds])));
          await fetchDocumentContent(selectNewIds[0]);
        } else {
          setSelectedIds((prev) => {
            if (prev.length > 0) {
              return prev.filter((id) => list.some((d) => d.id === id));
            }
            return list.filter((d) => d.status === 'ready').map((d) => d.id);
          });
          if (!activeDoc && list.length > 0) {
            await fetchDocumentContent(list[0].id);
          }
        }
      } catch {
        // Ignore network errors when backend is offline
      }
    },
    [activeDoc, fetchDocumentContent]
  );

  useEffect(() => {
    void (async () => {
      try {
        await fetch('/api/session', { method: 'POST' });
        setSessionReady(true);
        const res = await fetch('/api/health');
        if (res.ok) {
          const data = (await res.json()) as { backend?: BackendStatusInfo };
          if (data.backend) {
            setBackendStatus(data.backend);
            if (data.backend.connected) {
              await refreshDocuments();
            }
          }
        }
      } catch {
        setBackendStatus({ connected: false, detail: 'Backend unreachable' });
      }
    })();
    // Bootstrap once on mount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleUploadFiles = async (fileList: FileList | File[]) => {
    setUploadError(null);
    setIsUploading(true);
    try {
      const formData = new FormData();
      Array.from(fileList).forEach((file) => formData.append('files', file));

      const res = await fetch('/api/documents', {
        method: 'POST',
        body: formData,
      });
      const payload = (await res.json()) as {
        documents?: DocumentSummary[];
        document?: DocumentSummary;
        error?: string;
        detail?: string;
      };

      if (!res.ok) {
        setUploadError(payload.detail || payload.error || 'Upload failed.');
        return;
      }

      const uploadedList = payload.documents
        ? payload.documents
        : payload.document
          ? [payload.document]
          : [];
      const newIds = uploadedList.map((d) => d.id);
      await refreshDocuments(newIds);
    } catch {
      setUploadError('Network error while uploading file to backend.');
    } finally {
      setIsUploading(false);
    }
  };

  const handleDeleteDocument = async (id: string) => {
    const res = await fetch(`/api/documents/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    });
    if (!res.ok) {
      const data = (await res.json().catch(() => ({}))) as { error?: string };
      setUploadError(data.error || 'Failed to delete document.');
      return;
    }

    setSelectedIds((prev) => prev.filter((item) => item !== id));
    if (activeDoc?.id === id) {
      setActiveDoc(null);
    }
    if (activeCitation?.documentId === id) {
      setActiveCitation(null);
    }
    await refreshDocuments();
  };

  const handleInspectDocument = useCallback(
    (id: string) => {
      setActiveCitation(null);
      void fetchDocumentContent(id);
      setMobileTab('source');
    },
    [fetchDocumentContent]
  );

  const handleSelectCitation = useCallback(
    (citation: Citation, allCitations: Citation[]) => {
      setActiveCitation(citation);
      setMessageCitations(allCitations);
      if (activeDoc?.id !== citation.documentId) {
        void fetchDocumentContent(citation.documentId);
      }
      setMobileTab('source');
    },
    [activeDoc?.id, fetchDocumentContent]
  );

  const selectedReadyCount = documents.filter(
    (doc) => doc.status === 'ready' && selectedIds.includes(doc.id)
  ).length;

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-slate-50">
      {/* Top Bar */}
      <header className="flex shrink-0 items-center justify-between border-b border-slate-200 bg-white px-4 py-2.5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-blue-600 text-white shadow-sm">
            <Layers className="h-4 w-4" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-bold tracking-tight text-slate-900">
                Chat With Your Docs
              </h1>
              <span className="rounded-md bg-blue-50 px-1.5 py-0.5 text-[10px] font-semibold text-blue-700">
                PostgreSQL + pgvector
              </span>
            </div>
            <p className="hidden text-[11px] text-slate-500 sm:block">
              Three-column document intelligence workspace
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          <Link
            href="/diagnostics"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 transition hover:border-blue-300 hover:bg-blue-50/50 hover:text-blue-700"
          >
            <Activity className="h-3.5 w-3.5 text-blue-600" />
            <span>Diagnostics &amp; Eval</span>
          </Link>

          <div
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium ${
              backendStatus.connected
                ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                : 'border-amber-200 bg-amber-50 text-amber-800'
            }`}
          >
            {backendStatus.connected ? (
              <Server className="h-3 w-3" />
            ) : (
              <ServerOff className="h-3 w-3" />
            )}
            <span>
              {backendStatus.connected
                ? backendStatus.modelLabel || 'Backend Connected'
                : 'Backend Disconnected'}
            </span>
          </div>
        </div>
      </header>

      {/* Mobile Tab Switcher */}
      <div className="flex shrink-0 border-b border-slate-200 bg-white lg:hidden">
        {(
          [
            { id: 'documents', label: `Docs (${documents.length})` },
            { id: 'chat', label: 'AI Chat' },
            { id: 'source', label: 'Source' },
          ] as Array<{ id: MobileTab; label: string }>
        ).map((tab) => (
          <button
            key={tab.id}
            type="button"
            onClick={() => setMobileTab(tab.id)}
            className={`flex-1 py-2 text-xs font-semibold transition ${
              mobileTab === tab.id
                ? 'border-b-2 border-blue-600 text-blue-600'
                : 'text-slate-500'
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* Three-Column Workspace */}
      <main className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[300px_minmax(0,1fr)_420px] xl:grid-cols-[320px_minmax(0,1fr)_460px]">
        {/* Column 1: Upload & Document List */}
        <div
          className={`min-h-0 ${
            mobileTab === 'documents' ? 'block' : 'hidden lg:block'
          }`}
        >
          <DocumentPanel
            documents={documents}
            selectedIds={selectedIds}
            activeDocumentId={activeDoc?.id ?? null}
            isUploading={isUploading}
            uploadError={uploadError}
            backendConnected={backendStatus.connected}
            onUploadFiles={handleUploadFiles}
            onToggleSelect={(id) =>
              setSelectedIds((prev) =>
                prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
              )
            }
            onSelectAll={() =>
              setSelectedIds(
                documents.filter((d) => d.status === 'ready').map((d) => d.id)
              )
            }
            onClearSelection={() => setSelectedIds([])}
            onInspectDocument={handleInspectDocument}
            onDeleteDocument={handleDeleteDocument}
          />
        </div>

        {/* Column 2: AI Agent Chat */}
        <div
          className={`min-h-0 ${mobileTab === 'chat' ? 'block' : 'hidden lg:block'}`}
        >
          <ChatPanel
            sessionReady={sessionReady}
            selectedDocumentIds={selectedIds}
            selectedDocumentCount={selectedReadyCount}
            activeCitation={activeCitation}
            onSelectCitation={handleSelectCitation}
            onModelDetected={(modelLabel) =>
              setBackendStatus({ connected: true, modelLabel })
            }
          />
        </div>

        {/* Column 3: Agent Answer in Document */}
        <div
          className={`min-h-0 ${
            mobileTab === 'source' ? 'block' : 'hidden lg:block'
          }`}
        >
          <SourcePanel
            document={activeDoc}
            isLoading={isLoadingDoc}
            error={docLoadError}
            activeCitation={activeCitation}
            messageCitations={messageCitations}
            onSelectCitation={handleSelectCitation}
          />
        </div>
      </main>

      {/* Footer */}
      <footer className="hidden shrink-0 items-center justify-between border-t border-slate-200 bg-white px-4 py-1 text-[11px] text-slate-400 sm:flex">
        <span className="inline-flex items-center gap-1">
          <FileText className="h-3 w-3" />
          Session-Isolated Workspace — Next.js + Vercel AI SDK
        </span>
        <span>Unified PostgreSQL + pgvector · Docker Model Runner</span>
      </footer>
    </div>
  );
}
