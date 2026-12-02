import { proxyBackendJson } from '@/lib/backend';

export async function POST(request: Request) {
  return proxyBackendJson('/api/evaluations/run', request, { method: 'POST' });
}
