# Working in this repository

This file is for coding agents, and for people reviewing what agents did. It holds what has gone wrong here
before, so the next session does not have to learn it again. Add to it when a review, a scan or a run teaches
something that a test cannot hold. If a test can hold it, write the test instead.

## What this is

A governed question-answering platform: gates in code stand between a language model and the warehouse. The
gates, the evaluation and the tooling are the product. The agent is a replaceable part. A demo that answers a
question proves little; the claim that matters is what the system refuses, and that claim needs a test or a run.

## Before a change merges

- `pytest -q`, `python eval_harness.py` and `python control_eval.py` must pass (`APP_ENV=test` is set by `tests/conftest.py`).
- The `merge-gate` check rates the change low, medium or high from the files it touches (`tools/merge_gate.py`).
  A file is high unless the gate lists it as medium or low. Medium and high need an `## Evidence` section in the
  pull request with a `Tests:` line. High also needs a `Review:` line.
- A high-risk change gets a review by something other than its author: a person, or an agent that has not seen
  the work being written and is told to break it. Post what it found and what was done about each finding on the
  pull request, once the fixes are pushed. A review nobody can read is not evidence. The repository is public:
  a weakness that is still open is described there by its kind only, and in full after it is fixed.
- State what was not shown. "Tested against a fake connection only" is a normal thing to write here.

## Failure classes seen here, and where each is held

1. **Something outside the caller's role shapes what the caller sees.** A gate verdict that read hidden tables'
   words, a description that named a hidden parent table, a ranking that hidden documents could crowd.
   The fourth instance was found by the review of that test: whether the gate enforced at all depended on
   whether hidden tables had descriptions. Held by `tests/test_role_isolation.py`. A new surface that shows a
   caller anything goes in `_everything_the_caller_sees` there, and a deployment-wide setting worked out from the
   whole catalog is such a surface.
2. **A refusal that says more than "no".** Different messages for "not entitled" and "does not exist", or a
   count that includes hidden rows. Held by `tests/test_scan_findings.py`.
3. **A default that is only safe when someone remembers to set it.** `APP_ENV` unset once meant development.
   A default must be the safe value; the unsafe one must be asked for by name.
4. **Deriving behaviour from the environment instead of from the configuration a service was built with.** The
   first version of the default model check built a checker for the wrong provider and changed tests and
   evaluations with the shell's variables. Decide in `runtime.build_agent_deps`, pass it in explicitly.
5. **A fix made in one place when the weakness is in four.** After fixing an instance, search for its siblings
   before calling it done.
6. **A check that cannot fail.** Several tests here once passed with the code they guard deleted. For a new
   test, remove the change and watch it fail. `test_the_property_test_can_fail` is that idea kept as a test.
7. **An agent that gives up for a reason the report cannot show.** The Strands agent was refused nothing; it
   was never offered the right table, because it worded its own search. Before guessing at a model's behaviour,
   make the report record what the model was given (`turned_down`, `table_searches` in the evaluation report).
   Two guesses made before doing that cost a paid run each and were wrong.

8. **A limit held at each door and nowhere below them.** The 4,000-character limit on a question was in the API, the A2A door
   and AgentCore, and not in the workflow or the agent they call, so a new entry point would have had none. It is now in
   `gates.question_input_problem`, called by the workflow's first node and the Strands agent's entry, with one constant the
   doors share. A limit on what a caller sends goes there. Held by the must-refuse cases `ref-44` and `ref-45` and by tests
   in `tests/test_graph.py` and `tests/test_strands_agent.py`.

## Evaluation

- One run is not a rate. Sonnet scored 56 to 59 and then 62 on the same code. Say "one run" when it is one.
- A model that judges must itself be graded. The model check refuses when its reply is unclear; that is failing
  closed, not a judgment, and the evaluation summary counts it separately.
- Cases written by someone who knew the gap show direction, not how often the system is wrong.
- Changing any case, answerable or must-refuse (its question, query, persona, reason or what holds it), changes `REFERENCE_DIGEST`; the audit in `quality_eval.py` must still pass, including that
  every planted mistake is graded wrong.
- Never put a question or a reference query from the evaluation into a prompt.
- A must-refuse case names the one mechanism that must stop it (`held_by`), and a test holds its first refusal to that. A label
  that names one thing while another stops the case counts for more than it shows. A query the warehouse failed is not a refusal.
- A check that looks for a word must not be satisfied by the test's own fixture. The TypeScript must-refuse test once passed with
  the server refusing nothing, because the client's instructions contain the word it looked for. Assert on the tool's own reply.

## What is simulated

Nothing here has run against real Snowflake, Entra, Bedrock or AgentCore, and the owner has no access to them
for now. Tests use a local warehouse, a development identity provider and scripted models. Say "scripted model"
or "local warehouse" wherever a result rests on one. A scripted model shows that the platform acts correctly on
a given reply; it never shows that a real model gives that reply.

`tests/test_tenancy.py` compares what one partner is sent with and without another partner's traffic. It covers tools,
data domains and allowances on the MCP server, which is far narrower than the role-isolation test: partners granted the
same domain read the same rows. `auth.authenticate_user` refuses a partner identity unless `partner_surface` is set; a new
entry point must not set it without applying a partner's grant and allowances itself. A change to a tool's name, parameters or description
fails its contract test on purpose; move `TOOL_CONTRACT_VERSION` with the fingerprint.

Limits that more than one process must agree on (partner allowances, team budgets, the A2A per-caller limit, runs waiting
for review, one decision per review) are counted
through `shared_state.StateStore.update`, never in a module-level dict. The rule goes in the function passed to `update`,
which a backend may run more than once: it must be quick and have no other effect. A caller that gets `StateUnavailable`
refuses the request. Redis is tested against the `fakeredis` emulator everywhere, and against one real Redis 7 server only
when `TEST_REDIS_URL` is set. CI sets it to a `redis:7` container, with `REQUIRE_REAL_REDIS=1` so a missing server fails the
run instead of skipping; a local run without it has used the emulator only, and `pytest -rs` lists the skipped tests with that reason. Say "emulated
Redis" or "a single Redis server in CI" for what a result rests on. No cluster, failover, eviction, network partition or
managed service (ElastiCache) has been run, and Terraform creates no Redis. The lost-reply tests with `LosesTheReply` are
scripted in the client; the relay tests drop or hold back a real transaction, on purpose, on localhost. A retry in
`RedisStore.update` learns whether its earlier write landed from the update's own done key, never from the value: another
writer may have replaced the value in between, and a test that leaves that writer out proves less than it seems to. Real-server tests use a key prefix of
their own in the database the address names and delete only their own keys: never `FLUSHDB`, never another database.

`a2a_agent.py` is a front door only: it must release exactly what `graph.run_query` returns for the caller, and never
hand the A2A SDK request headers other than the protocol version. Another agent's message is untrusted text, like a user's.
`clients/assistant-ts` pins the MCP tools' definitions in `tool-baseline.json`. If you change a tool's name, description or
parameters, its tests fail until the baseline is re-pinned (`npm run pin`) and `TOOL_CONTRACT_VERSION` moves. Re-pinning is the
statement that a person read the new descriptions.

A tool goes on Lambda (`lambda_tools.py`) only if its whole input is its arguments: the gateway does not pass the caller's
token to a Lambda target. Anything that reads governed data belongs on the MCP server. The Terraform is validated in CI and
has never been applied; do not describe it as deployed.

`tests/test_adapter_contracts.py` holds the Entra and Snowflake adapters to the author's reading of what those services document, using
the real client libraries where one exists (PyJWT's key-set client, MSAL) over a strict stand-in. Bedrock has the
same in `tests/test_bedrock_models.py` through botocore's `Stubber`. When you change what an adapter sends, change
the stand-in only if the service's documentation says so, and cite it. These tests are still simulated.

## Mechanics that have bitten

- Capture the exit code of a test run (`rc=$?`) before piping its output; a pipe to `tail` hides a failure.
- After `git push`, confirm the remote has the commit before starting a workflow on that branch.
- `git fetch origin` in a worktree may fetch only the current branch. Fetch `main` by name before branching.
- A workflow started on a branch tests that branch, not main. Rebase or merge main first.
- Live runs cost money. Read what a run recorded before starting another.

## Things not to do

- Do not put findings from a security scan in a public log, issue or description before they are fixed.
- Do not type or paste keys, passwords or payment details anywhere. The owner does that.
- Do not write deliverables for people as Markdown files. This file and the README are the exceptions a
  repository needs.

A claim that something works across replicas needs a test in `tests/test_replicas.py`, which starts real processes. Two
objects in one test process share memory and prove nothing about replicas. The MCP server must stay stateless: a tool
that needs a session (a stream, a subscription, server-to-client calls) breaks every replica but the one that opened it.
