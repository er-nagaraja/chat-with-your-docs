'use client';

import { useRef, useState } from 'react';
import {
  CheckSquare,
  FileText,
  Loader2,
  Square,
  Trash2,
  Upload,
} from 'lucide-react';
import type { DocumentSummary } from '@/types/chat';

interface DocumentPanelProps {
  documents: DocumentSummary[];
  selectedIds: string[];
  activeDocumentId: string | null;
  isUploading: boolean;
  uploadError: string | null;
  backendConnected: boolean;
  onUploadFiles: (files: FileList | File[]) => Promise<void>;
  onToggleSelect: (id: string) => void;
  onSelectAll: () => void;
  onClearSelection: () => void;
  onInspectDocument: (id: string) => void;
  onDeleteDocument: (id: string) => Promise<void>;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function DocumentPanel({
  documents,
  selectedIds,
  activeDocumentId,
  isUploading,
  uploadError,
  backendConnected,
  onUploadFiles,
  onToggleSelect,
  onSelectAll,
  onClearSelection,
  onInspectDocument,
  onDeleteDocument,
}: DocumentPanelProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const handleDrop = async (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    if (event.dataTransfer.files && event.dataTransfer.files.length > 0) {
      await onUploadFiles(event.dataTransfer.files);
    }
  };

  const handleDelete = async (event: React.MouseEvent, id: string) => {
    event.stopPropagation();
    setDeletingId(id);
    try {
      await onDeleteDocument(id);
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <aside className="flex h-full flex-col border-r border-slate-200 bg-white">
      <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">1. Documents</h2>
          <p className="text-xs text-slate-500">Upload &amp; select search scope</p>
        </div>
        <span className="rounded-full bg-slate-100 px-2 py-0.5 text-xs font-medium text-slate-600">
          {documents.length}
        </span>
      </div>

      {/* Upload Dropzone */}
      <div className="border-b border-slate-100 p-3">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-3 py-4 text-center transition ${
            isDragging
              ? 'border-blue-500 bg-blue-50'
              : 'border-slate-200 bg-slate-50/70 hover:border-blue-400 hover:bg-blue-50/40'
          }`}
        >
          {isUploading ? (
            <Loader2 className="mb-1.5 h-5 w-5 animate-spin text-blue-600" />
          ) : (
            <Upload className="mb-1.5 h-5 w-5 text-blue-600" />
          )}
          <span className="text-xs font-medium text-slate-800">
            {isUploading ? 'Sending to backend...' : 'Drop files or click to upload'}
          </span>
          <span className="mt-0.5 text-[11px] text-slate-500">
            PDF, TXT, MD, CSV, JSON
          </span>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".pdf,.txt,.md,.csv,.json"
            className="hidden"
            onChange={async (e) => {
              if (e.target.files && e.target.files.length > 0) {
                await onUploadFiles(e.target.files);
                e.target.value = '';
              }
            }}
          />
        </div>

        {uploadError && (
          <p className="mt-2 rounded-lg border border-red-200 bg-red-50 px-2.5 py-1.5 text-xs text-red-700">
            {uploadError}
          </p>
        )}

        <div className="mt-2.5 flex items-center justify-between gap-2 text-[11px]">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onSelectAll}
              className="font-medium text-blue-600 hover:text-blue-700"
            >
              Select all
            </button>
            <span className="text-slate-300">|</span>
            <button
              type="button"
              onClick={onClearSelection}
              className="font-medium text-slate-500 hover:text-slate-700"
            >
              Clear
            </button>
          </div>
          <span className="text-slate-400">
            {selectedIds.length} selected
          </span>
        </div>
      </div>

      {/* Document List */}
      <div className="flex-1 overflow-y-auto p-2.5">
        {documents.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center px-4 text-center">
            <FileText className="mb-2 h-8 w-8 text-slate-300" />
            <p className="text-xs font-medium text-slate-600">
              {backendConnected
                ? 'No documents uploaded yet'
                : 'Waiting for backend service'}
            </p>
            <p className="mt-1 text-[11px] text-slate-400">
              {backendConnected
                ? 'Upload a PDF, TXT, or Markdown file above to start chatting.'
                : 'Start the backend API to upload, index, and list documents.'}
            </p>
          </div>
        ) : (
          <ul className="space-y-1.5">
            {documents.map((doc) => {
              const isSelected = selectedIds.includes(doc.id);
              const isViewing = activeDocumentId === doc.id;

              const statusBadge =
                doc.status === 'ready'
                  ? 'bg-emerald-50 text-emerald-700'
                  : doc.status === 'processing'
                    ? 'bg-amber-50 text-amber-700'
                    : 'bg-red-50 text-red-700';

              const statusLabel =
                doc.status === 'ready'
                  ? 'Ready'
                  : doc.status === 'processing'
                    ? 'Indexing'
                    : 'Error';

              return (
                <li
                  key={doc.id}
                  onClick={() => onInspectDocument(doc.id)}
                  className={`group cursor-pointer rounded-xl border p-2.5 transition ${
                    isViewing
                      ? 'border-blue-300 bg-blue-50/60 shadow-sm'
                      : 'border-slate-200/80 bg-white hover:border-slate-300 hover:bg-slate-50'
                  }`}
                >
                  <div className="flex items-start gap-2">
                    <button
                      type="button"
                      aria-label={`Include ${doc.name} in search`}
                      onClick={(e) => {
                        e.stopPropagation();
                        onToggleSelect(doc.id);
                      }}
                      className="mt-0.5 shrink-0 text-slate-400 hover:text-blue-600"
                    >
                      {isSelected ? (
                        <CheckSquare className="h-4 w-4 text-blue-600" />
                      ) : (
                        <Square className="h-4 w-4" />
                      )}
                    </button>

                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-1.5">
                        <p className="truncate text-xs font-semibold text-slate-800">
                          {doc.name}
                        </p>
                        <button
                          type="button"
                          aria-label={`Delete ${doc.name}`}
                          disabled={deletingId === doc.id}
                          onClick={(e) => handleDelete(e, doc.id)}
                          className="shrink-0 rounded p-1 text-slate-400 opacity-70 transition hover:bg-red-50 hover:text-red-600 group-hover:opacity-100"
                        >
                          {deletingId === doc.id ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          ) : (
                            <Trash2 className="h-3.5 w-3.5" />
                          )}
                        </button>
                      </div>

                      <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[11px] text-slate-500">
                        <span
                          className={`inline-flex items-center rounded-full px-1.5 py-0.5 text-[10px] font-medium ${statusBadge}`}
                        >
                          {statusLabel}
                        </span>
                        <span>{formatBytes(doc.sizeBytes)}</span>
                        {(doc.pageCount || doc.lineCount) && (
                          <>
                            <span>·</span>
                            <span>
                              {doc.pageCount
                                ? `${doc.pageCount} pg`
                                : `${doc.lineCount} lines`}
                            </span>
                          </>
                        )}
                      </div>

                      {doc.error && (
                        <p className="mt-1 text-[11px] text-red-600">{doc.error}</p>
                      )}
                    </div>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </aside>
  );
}
