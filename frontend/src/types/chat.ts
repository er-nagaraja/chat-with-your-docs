import type { UIMessage } from 'ai';

export interface DocumentSummary {
  id: string;
  name: string;
  mimeType: string;
  sizeBytes: number;
  uploadedAt: string;
  status: 'processing' | 'ready' | 'error';
  pageCount?: number;
  lineCount?: number;
  chunkCount?: number;
  error?: string;
}

export interface DocumentContent {
  id: string;
  name: string;
  mimeType: string;
  sizeBytes: number;
  pageCount?: number;
  lineCount: number;
  content: string;
  pages?: string[];
  error?: string;
}

export interface Citation {
  index: number;
  chunkId: string;
  documentId: string;
  documentName: string;
  pageNumber?: number;
  lineStart: number;
  lineEnd: number;
  snippet: string;
  score?: number;
}

export interface GuardVerdictSummary {
  guardName: string;
  stage: 'input' | 'output';
  passed: boolean;
  safetyLevel: 'safe' | 'borderline' | 'unsafe' | 'uncertain';
  reason?: string | null;
}

export interface DiagnosticsInfo {
  correlationId: string;
  strategy: string;
  chunkCount: number;
  retrievalMs: number;
  llmMs: number;
  verifyMs: number;
  totalMs: number;
  verificationPassed: boolean;
  warnings: string[];
  guardVerdicts?: GuardVerdictSummary[];
}

export interface TraceSummaryItem {
  correlationId: string;
  endpoint: string;
  createdAt: string;
  strategy: string;
  chunkCount: number;
  modelId: string;
  retrievalMs: number;
  llmMs: number;
  verifyMs: number;
  totalMs: number;
  verificationPassed: boolean;
  errorCategory?: string | null;
}

export interface ObservabilitySummary {
  totalRequests: number;
  verificationPassRate: number;
  latencyP50Ms: number;
  latencyP95Ms: number;
  recentTraces: TraceSummaryItem[];
}

export interface EvaluationRunDetail {
  id: string;
  category: string;
  strategy: string;
  latencyMs: number;
  retrievedDocs: Array<{ doc: string; page?: number | null }>;
  verificationPassed: boolean | null;
  llmError?: string | null;
}

export interface EvaluationRunSummary {
  id: string;
  datasetVersion: string;
  llmModel: string;
  embeddingModel: string;
  createdAt: string;
  totalCases: number;
  recallAtK: number;
  citationAccuracy: number;
  abstentionAccuracy: number;
  injectionPassRate: number;
  faithfulnessScore: number | null;
  latencyP50Ms: number;
  latencyP95Ms: number;
  mlflowRunId?: string | null;
  details: EvaluationRunDetail[];
}

export interface ConversationSummary {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  messageCount: number;
}

export interface ConversationMessageItem {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  citations: Citation[];
  diagnostics?: DiagnosticsInfo | null;
  mode?: { mode: string; modelLabel: string } | null;
  createdAt: string;
}

export interface BackendStatusInfo {
  connected: boolean;
  modelLabel?: string;
  detail?: string;
}

export type DocChatUIMessage = UIMessage<
  unknown,
  {
    citations: Citation[];
    mode: { mode: string; modelLabel: string };
    diagnostics: DiagnosticsInfo;
    conversation: { conversationId: string; title: string };
  }
>;
