/**
 * Write tool-baseline.json from a running MCP server. Run this only after reading the tools' descriptions:
 * committing the baseline is the statement that a person reviewed them.
 *   MCP_URL=... MCP_TOKEN=... MCP_CONTRACT=... npm run pin            (shows what changed, writes nothing)
 *   MCP_URL=... MCP_TOKEN=... MCP_CONTRACT=... npm run pin -- --write
 */
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { fingerprintTools, type ToolSet } from 'ai';
import { connectPlatform } from '../src/platform.js';

const baselinePath = new URL('../tool-baseline.json', import.meta.url);
const previous = existsSync(baselinePath) ? (JSON.parse(readFileSync(baselinePath, 'utf8')) as { contract: string; tools: Record<string, string> }) : undefined;
const contract = process.env.MCP_CONTRACT ?? '';
if (!contract.trim()) throw new Error('Set MCP_CONTRACT to the server\'s TOOL_CONTRACT_VERSION.');

const client = await connectPlatform({ url: process.env.MCP_URL ?? '', token: process.env.MCP_TOKEN ?? '' });
try {
  const tools = (await client.tools()) as ToolSet;
  const fingerprints = await fingerprintTools(tools);
  for (const [name, tool] of Object.entries(tools)) {
    const state = !previous?.tools[name] ? 'NEW' : previous.tools[name] === fingerprints[name] ? 'unchanged' : 'CHANGED';
    console.log(`${state.padEnd(9)} ${name}: ${(tool as { description?: string }).description ?? ''}`);
  }
  for (const name of Object.keys(previous?.tools ?? {})) if (!(name in fingerprints)) console.log(`REMOVED   ${name}`);
  if (!process.argv.includes('--write')) {
    console.log('Nothing written. Read the descriptions above, then run again with --write.');
  } else {
    writeFileSync(baselinePath, JSON.stringify({ contract, tools: fingerprints }, null, 2) + '\n');
    console.log(`Pinned ${Object.keys(fingerprints).length} tools at contract ${contract}.`);
  }
} finally {
  await client.close();
}
