variable "region" {
  type        = string
  description = "AWS region for the agent runtime and Bedrock."
}

variable "name" {
  type        = string
  default     = "enterprise_ai_platform"
  description = "Name of the AgentCore runtime."
}

variable "image_tag" {
  type        = string
  description = "Tag of the container image in ECR to run."
}

variable "subnet_ids" {
  type        = list(string)
  description = "Private subnets for the runtime. Model calls and data stay inside this VPC."
}

variable "security_group_ids" {
  type        = list(string)
  description = "Security groups for the runtime."
}

variable "entra_tenant_id" {
  type        = string
  description = "Microsoft Entra tenant that issues user tokens."
}

variable "api_audience" {
  type        = string
  description = "Audience of inbound user tokens (the platform API's app registration)."
}

variable "allowed_client_ids" {
  type        = list(string)
  description = "Client applications (people's apps and scheduled jobs) allowed to call the platform, matched against the token's azp."
}

variable "bedrock_model_arns" {
  type        = list(string)
  description = "Foundation models and inference profiles the agent may invoke."
}

variable "environment" {
  type        = map(string)
  description = "Further non-secret settings for the container. Must include the Snowflake account and warehouse."

  validation {
    condition     = alltrue([for key in ["SNOWFLAKE_ACCOUNT", "SNOWFLAKE_WAREHOUSE"] : contains(keys(var.environment), key)])
    error_message = "environment must set SNOWFLAKE_ACCOUNT and SNOWFLAKE_WAREHOUSE."
  }
}

variable "memory_event_expiry_days" {
  type        = number
  default     = 180
  description = "Retention for AgentCore Memory events."
}

variable "entra_client_id" {
  type        = string
  description = "Application (client) id of the platform API's Entra app registration."
}

variable "snowflake_scope_prefix" {
  type        = string
  description = "Snowflake OAuth resource, for example api://<snowflake app id>."
}

variable "agent_model" {
  type        = string
  description = "Bedrock model id or inference profile the agent runs on. Must be covered by bedrock_model_arns."
}

variable "obo_credential_provider_name" {
  type        = string
  description = "AgentCore Identity credential provider used for the on-behalf-of exchange."
}

variable "m2m_credential_provider_name" {
  type        = string
  description = "AgentCore Identity credential provider used for scheduled jobs."
}

variable "identity_resource_arns" {
  type        = list(string)
  description = "ARNs of the workload identity, token vault and credential providers this agent may use."
}

variable "credential_secret_arns" {
  type        = list(string)
  description = "Secrets Manager ARNs holding the credential providers' client secrets."
}

variable "service_principals_json" {
  type        = string
  default     = "[]"
  description = "Registered scheduled jobs: client id, service account, execution role and allowed DAG ids. Holds no secrets."
}

variable "catalog_path" {
  type        = string
  default     = "/app/deploy/catalog.json"
  description = "Path in the image of the catalog exported from Snowflake (see the Dockerfile)."
}

variable "retriever_backend" {
  type        = string
  description = "Document retrieval backend. snowflake also needs PASSAGES_TABLE and SNOWFLAKE_CONNECTION_NAME in var.environment; vector and hybrid need CORPUS_PATH."

  validation {
    condition     = contains(["snowflake", "vector", "hybrid"], var.retriever_backend)
    error_message = "retriever_backend must be snowflake, vector or hybrid."
  }
}

variable "kms_key_arn" {
  type        = string
  default     = null
  description = "Customer-managed KMS key for the image repository. AWS-managed encryption when null."
}

# ---------------------------------------------------------------------------------------------------------------
# ECS services (ecs.tf): the API and the MCP server
# ---------------------------------------------------------------------------------------------------------------

variable "enable_services" {
  type        = bool
  default     = false
  description = "Create the ECS cluster, the API service and the MCP server behind an internal load balancer."
}

variable "vpc_id" {
  type        = string
  default     = null
  description = "VPC for the load balancer and the services. Required when enable_services is true."
}

variable "certificate_arn" {
  type        = string
  default     = null
  description = "ACM certificate for the load balancer's HTTPS listener. Required when enable_services is true."
}

variable "client_cidr_blocks" {
  type        = list(string)
  default     = []
  description = "Networks allowed to reach the internal load balancer on 443. Empty means nobody can."
}

variable "api_desired_count" {
  type        = number
  default     = 1
  description = "Tasks of the API service. More than one needs what the tasks must share to be shared: checkpoint_backend = postgres (runs waiting for review) and a state_store other than memory (limits, the count of waiting runs, one decision per run). Two API processes sharing both have been run on one machine with SQLite standing in; Postgres and a load balancer in front have not."

  validation {
    condition     = var.api_desired_count >= 1 && var.api_desired_count <= 10 && (var.api_desired_count == 1 || (var.checkpoint_backend == "postgres" && (var.state_store != "memory" || contains(keys(var.service_secret_arns), "STATE_STORE"))))
    error_message = "More than one API task (up to 10) needs checkpoint_backend = postgres and a shared state_store. Otherwise each task would keep its own waiting reviews and its own limits."
  }
}

variable "mcp_desired_count" {
  type        = number
  default     = 1
  description = "Tasks of the MCP server. It runs stateless, so any task can answer any request; more than one needs a state_store other than memory so that partner allowances are counted once."

  validation {
    condition     = var.mcp_desired_count >= 1 && var.mcp_desired_count <= 10 && (var.mcp_desired_count == 1 || var.state_store != "memory" || contains(keys(var.service_secret_arns), "STATE_STORE"))
    error_message = "More than one MCP task (up to 10) needs a shared state_store. Otherwise each task would allow every partner its full allowance."
  }
}

variable "checkpoint_backend" {
  type        = string
  default     = "sqlite"
  description = "Where the API keeps runs waiting for human review (CHECKPOINT_BACKEND). sqlite is a file on the task's own disk and is lost with the task. postgres needs CHECKPOINT_DSN in service_secret_arns; no database is created here and none has been run against."

  validation {
    condition     = contains(["sqlite", "postgres"], var.checkpoint_backend)
    error_message = "checkpoint_backend is sqlite or postgres."
  }

  validation {
    condition     = var.checkpoint_backend == "sqlite" || contains(keys(var.service_secret_arns), "CHECKPOINT_DSN")
    error_message = "checkpoint_backend = postgres needs CHECKPOINT_DSN in service_secret_arns."
  }
}

variable "mcp_tenancy" {
  type        = string
  default     = "off"
  description = "MCP_TENANCY for the MCP server: partners (other organisations, needs mcp_partners_file) or off (this organisation only)."

  validation {
    condition     = contains(["partners", "off"], var.mcp_tenancy)
    error_message = "mcp_tenancy must be partners or off."
  }
}

variable "mcp_partners_file" {
  type        = string
  default     = "/app/deploy/partners.json"
  description = "Path in the image of the partner list (tenancy.py). Given to both services, so the API refuses partner identities."
}

variable "mcp_public_url" {
  type        = string
  default     = null
  description = "URL clients use for the MCP server, for example https://ai.internal.example.com/mcp. Required when enable_services is true."
}

variable "team_token_budgets_json" {
  type        = string
  default     = ""
  description = "TEAM_TOKEN_BUDGETS_JSON for the API: daily token allowance per team, with a '*' entry. Empty means no team limits."
}

variable "otlp_endpoint" {
  type        = string
  default     = ""
  description = "OTLP collector endpoint for traces. Empty means traces are not exported."
}

# ---------------------------------------------------------------------------------------------------------------
# Gateway tools (lambda.tf): identity-free tools as a Lambda function behind AgentCore Gateway
# ---------------------------------------------------------------------------------------------------------------

variable "enable_gateway_tools" {
  type        = bool
  default     = false
  description = "Create the tools Lambda function, an AgentCore Gateway and the Lambda target."
}

variable "tools_reserved_concurrency" {
  type        = number
  default     = 10
  description = "Most copies of the tools function that may run at once. A ceiling on what a flood of calls can cost."
}

variable "service_secret_arns" {
  type        = map(string)
  default     = {}
  description = "Secrets Manager ARNs given to both services as environment variables, by variable name. ENTRA_CLIENT_SECRET is required for the services to start; CHECKPOINT_DSN when the API uses postgres."
}

variable "logs_kms_key_arn" {
  type        = string
  default     = null
  description = "KMS key for the CloudWatch log groups. Its key policy must allow the CloudWatch Logs service; the image repository's key usually does not."
}

variable "state_store" {
  type        = string
  default     = "memory"
  description = "Where partner allowances, team budgets, the A2A per-caller limit, the count of runs waiting for review and the one-decision-per-review lease are kept (STATE_STORE): memory, or a redis:// or rediss:// address that both services can reach. No Redis is created here and none has been tested against; a URL that carries a password belongs in service_secret_arns as STATE_STORE instead."

  validation {
    condition     = var.state_store == "memory" || (can(regex("^rediss?://[^@?#[:space:]]+$", var.state_store)))
    error_message = "state_store is memory, or a redis:// or rediss:// address with no credentials and no query string in it."
  }

  validation {
    condition     = length(var.state_store) > 0 && !contains(keys(var.environment), "STATE_STORE")
    error_message = "Set the store with state_store (or as a secret in service_secret_arns), not in environment: an entry there would be overridden."
  }
}

variable "store_egress" {
  type = list(object({
    security_group_id = string
    port              = number
  }))
  default     = []
  description = "Ports the tasks may reach on the security groups of stores that already exist: 5432 on the Postgres that holds runs waiting for review, 6379 or 6380 on the Redis named by state_store. The tasks' only other way out is HTTPS. More than one task needs these; nothing here creates the stores."
}
