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

export type RouteConfig = { mcpUrl: string; baseline: ToolBaseline; model?: LanguageModel; fetch?: typeof fetch };

const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

export function createRoute(config: RouteConfig) {
  return async function POST(request: Request): Promise<Response> {
    const header = request.headers.get('authorization') ?? '';
    const token = header.toLowerCase().startsWith('bearer ') ? header.slice(7).trim() : '';
    if (!token) return json(401, { error: 'Sign in first.' });
    let question: unknown;
    try {
      question = ((await request.json()) as { question?: unknown }).question;
    } catch {
      return json(400, { error: 'Send JSON with a question.' });
    }
    if (typeof question !== 'string' || !question.trim() || question.length > 2000) return json(400, { error: 'Send a question of up to 2000 characters.' });

    // The model comes from configuration on the server, never from the request.
    const model = config.model ?? bedrock(process.env.ASSISTANT_MODEL ?? '');
    let client;
    try {
      client = await connectPlatform({ url: config.mcpUrl, token, ...(config.fetch ? { fetch: config.fetch } : {}) });
      const tools = await pinnedTools(client, config.baseline);
      return json(200, await answer({ model, tools, question }));
    } catch (error) {
      if (error instanceof ToolContractError) return json(503, { error: 'The data tools changed and are waiting for review.' });
      return json(502, { error: 'The data tools could not be reached, or refused this sign-in.' });    // no detail: it can quote the token or the server
    } finally {
      await client?.close().catch(() => undefined);
    }
  };
}
