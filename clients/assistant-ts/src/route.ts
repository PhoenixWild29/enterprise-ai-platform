/**
 * A route handler in the shape Next.js expects (`export async function POST(request: Request)`), kept free of any
 * Next.js import so it can be tested as a plain function.
 *
 * The response is JSON, not a stream. The citation check needs the whole answer before any of it is shown, and a
 * stream would put unchecked text on the screen first.
 */
import { bedrock } from '@ai-sdk/amazon-bedrock';
import type { LanguageModel } from 'ai';
import { answer, connectPlatform, pinnedTools, ToolContractError, type ToolBaseline } from './platform.js';

export type RouteConfig = { mcpUrl: string; baseline: ToolBaseline; model?: LanguageModel; fetch?: typeof fetch; timeoutMs?: number };

const MAX_BODY_BYTES = 16 * 1024;
const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
/** Server-side note of what failed: the kind of error only. Its message can carry the server address or request text. */
const note = (where: string, error: unknown) => console.error(`assistant-route ${where}: ${error instanceof Error ? error.constructor.name : typeof error}`);

export function createRoute(config: RouteConfig) {
  // The model comes from configuration on the server, never from the request, and a missing one stops start-up.
  const modelId = process.env.ASSISTANT_MODEL ?? '';
  if (!config.model && !modelId.trim()) throw new Error('Set ASSISTANT_MODEL to a Bedrock model id.');
  const model = config.model ?? bedrock(modelId);

  return async function POST(request: Request): Promise<Response> {
    const [scheme, token = ''] = (request.headers.get('authorization') ?? '').trim().split(/\s+/, 2);
    if (scheme?.toLowerCase() !== 'bearer' || !token) return json(401, { error: 'Sign in first.' });
    // Refused before the body is read: nothing is parsed for a request that is too large or does not say its size.
    const length = Number(request.headers.get('content-length') ?? NaN);
    if (!Number.isInteger(length) || length > MAX_BODY_BYTES) return json(413, { error: 'Send a JSON body of at most 16 KB with its Content-Length.' });
    let question: unknown;
    try {
      question = ((await request.json()) as { question?: unknown }).question;
    } catch {
      return json(400, { error: 'Send JSON with a question.' });
    }
    if (typeof question !== 'string' || !question.trim() || question.length > 2000) return json(400, { error: 'Send a question of up to 2000 characters.' });

    let client;
    try {
      let tools;
      try {
        client = await connectPlatform({ url: config.mcpUrl, token, ...(config.fetch ? { fetch: config.fetch } : {}), ...(config.timeoutMs ? { timeoutMs: config.timeoutMs } : {}) });
        tools = await pinnedTools(client, config.baseline);
      } catch (error) {
        note('tools', error);
        if (error instanceof ToolContractError) return json(503, { error: 'The data tools changed and are waiting for review.' });
        return json(502, { error: 'The data tools could not be reached, or refused this sign-in.' });
      }
      try {
        return json(200, await answer({ model, tools, question, ...(config.timeoutMs ? { timeoutMs: config.timeoutMs } : {}) }));
      } catch (error) {
        note('model', error);
        return json(502, { error: 'The model could not answer.' });
      }
    } finally {
      await client?.close().catch(() => undefined);
    }
  };
}
