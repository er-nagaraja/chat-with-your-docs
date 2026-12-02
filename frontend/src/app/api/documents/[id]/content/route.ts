import { proxyBackendJson } from '@/lib/backend';

export async function GET(
  request: Request,
  context: { params: Promise<{ id: string }> }
) {
  const { id } = await context.params;
  return proxyBackendJson(
    `/api/documents/${encodeURIComponent(id)}/content`,
    request,
    { method: 'GET' }
  );
}
