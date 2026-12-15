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
  description = "Tasks of the API service."

  validation {
    condition     = var.api_desired_count == 1
    error_message = "The API keeps human-review holds and team budgets in one process's memory. Run one task until those are in a shared store."
  }
}

variable "mcp_desired_count" {
  type        = number
  default     = 1
  description = "Tasks of the MCP server."

  validation {
    condition     = var.mcp_desired_count == 1
    error_message = "The MCP server keeps partner allowances in one process's memory. Run one task until those are in a shared store."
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
