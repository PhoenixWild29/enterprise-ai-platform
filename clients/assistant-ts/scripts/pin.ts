/**
 * Write tool-baseline.json from a running MCP server. Run this only after reading the tools' descriptions:
 * committing the baseline is the statement that a person reviewed them.
 *   MCP_URL=... MCP_TOKEN=... npm run pin
 */
import { writeFileSync } from 'node:fs';
import { fingerprintTools, type ToolSet } from 'ai';
import { connectPlatform } from '../src/platform.js';

const client = await connectPlatform({ url: process.env.MCP_URL ?? '', token: process.env.MCP_TOKEN ?? '' });
try {
  const tools = (await client.tools()) as ToolSet;
  const baseline = { contract: process.env.MCP_CONTRACT ?? 'unversioned', tools: await fingerprintTools(tools) };
  writeFileSync(new URL('../tool-baseline.json', import.meta.url), JSON.stringify(baseline, null, 2) + '\n');
  console.log(`Pinned ${Object.keys(baseline.tools).length} tools at contract ${baseline.contract}.`);
} finally {
  await client.close();
}
