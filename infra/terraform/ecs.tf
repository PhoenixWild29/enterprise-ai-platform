# The API (main.py) and the MCP server (mcp_server.py) as ECS Fargate services behind an internal load balancer.
#
# NOT YET APPLIED. `terraform validate` runs in CI; nothing here has been planned against an account.
#
# Why ECS for these and not Lambda or AgentCore Runtime: both are long-running HTTP services that hold state
# between requests (review holds, budgets, partner allowances, the MCP session). The agent itself runs on
# AgentCore Runtime (main.tf); tools with no caller identity run on Lambda (lambda.tf).
#
# Both services use the image built from the repository's Dockerfile, with a different command.
#
# One task each by default. More than one is allowed by variables.tf only when what the tasks must agree on is in
# stores they share (state_store, and checkpoint_backend = postgres for the API); the services check the same
# thing again when they start. There is no autoscaling. With one task a deployment stops the old task before
# starting the new one, which is a short outage and empties what that task held in memory or on its own disk.
# With more than one, tasks are replaced a few at a time.

locals {
  services_name = replace(var.name, "_", "-")
  image         = "${aws_ecr_repository.agent.repository_url}:${var.image_tag}"

  # Settings both services share. No secrets here: task definitions are stored in plain text. Secrets come from
  # Secrets Manager through var.service_secret_arns and are injected by ECS when the task starts.
  service_secrets = [for name, arn in var.service_secret_arns : { name = name, valueFrom = arn }]
  # The MCP server holds no runs for review, so it is not given the credential of the database that holds them.
  mcp_secrets = [for name, arn in var.service_secret_arns : { name = name, valueFrom = arn } if name != "CHECKPOINT_DSN"]

  service_environment = merge(
    var.environment,
    # Not set here when it comes from a secret: ECS refuses a name that is in both lists.
    contains(keys(var.service_secret_arns), "STATE_STORE") ? {} : { STATE_STORE = var.state_store },
    {
      APP_ENV                     = "production"
      IDENTITY_PROVIDER           = "entra"
      WAREHOUSE_BACKEND           = "snowflake"
      RETRIEVER_BACKEND           = var.retriever_backend
      CATALOG_PATH                = var.catalog_path
      AWS_REGION                  = var.region
      AGENT_MODEL                 = var.agent_model
      ENTRA_TENANT_ID             = var.entra_tenant_id
      ENTRA_CLIENT_ID             = var.entra_client_id
      ENTRA_API_AUDIENCE          = var.api_audience
      ENTRA_ALLOWED_CLIENT_IDS    = join(",", var.allowed_client_ids)
      SNOWFLAKE_SCOPE_PREFIX      = var.snowflake_scope_prefix
      SERVICE_PRINCIPALS_JSON     = var.service_principals_json
      OTEL_EXPORTER_OTLP_ENDPOINT = var.otlp_endpoint
    },
    # The partner list goes to both services: the MCP server admits partners, the API refuses their identities.
    var.mcp_tenancy == "partners" ? { MCP_PARTNERS_FILE = var.mcp_partners_file } : {},
  )
}

resource "aws_ecs_cluster" "services" {
  count = var.enable_services ? 1 : 0
  name  = local.services_name

  lifecycle {
    precondition {
      condition     = var.vpc_id != null && var.certificate_arn != null && var.mcp_public_url != null
      error_message = "enable_services needs vpc_id, certificate_arn and mcp_public_url."
    }

    precondition {
      condition     = contains(keys(var.service_secret_arns), "ENTRA_CLIENT_SECRET")
      error_message = "service_secret_arns must include ENTRA_CLIENT_SECRET: neither service starts without it."
    }
  }

  setting {
    name  = "containerInsights"
    value = "enabled"
  }
}

resource "aws_cloudwatch_log_group" "service" {
  for_each          = var.enable_services ? toset(["api", "mcp"]) : toset([])
  name              = "/ecs/${local.services_name}/${each.key}"
  retention_in_days = 30
  kms_key_id        = var.logs_kms_key_arn
}

data "aws_iam_policy_document" "ecs_assume" {
  count = var.enable_services ? 1 : 0

  statement {
    effect  = "Allow"
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [local.account_id]
    }
  }
}

# What ECS needs to start a task: pull the image, write logs.
data "aws_iam_policy_document" "ecs_execution" {
  count = var.enable_services ? 1 : 0

  statement {
    sid       = "PullImageAuth"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    sid       = "PullImage"
    actions   = ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability"]
    resources = [aws_ecr_repository.agent.arn]
  }

  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = [for group in aws_cloudwatch_log_group.service : "${group.arn}:*"]
  }

  # Only the secrets named for these services, nothing else in Secrets Manager.
  dynamic "statement" {
    for_each = length(var.service_secret_arns) == 0 ? [] : [1]
    content {
      sid       = "ServiceSecrets"
      actions   = ["secretsmanager:GetSecretValue"]
      resources = values(var.service_secret_arns)
    }
  }
}

resource "aws_iam_role" "ecs_execution" {
  count              = var.enable_services ? 1 : 0
  name               = "${local.services_name}-ecs-execution"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume[0].json
}

resource "aws_iam_role_policy" "ecs_execution" {
  count  = var.enable_services ? 1 : 0
  role   = aws_iam_role.ecs_execution[0].id
  policy = data.aws_iam_policy_document.ecs_execution[0].json
}

# What the API may do once running: call the named models. The MCP server calls no model and gets no policy.
data "aws_iam_policy_document" "api_task" {
  count = var.enable_services ? 1 : 0

  statement {
    sid       = "InvokeApprovedModels"
    actions   = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
    resources = var.bedrock_model_arns
  }
}

resource "aws_iam_role" "api_task" {
  count              = var.enable_services ? 1 : 0
  name               = "${local.services_name}-api-task"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume[0].json
}

resource "aws_iam_role_policy" "api_task" {
  count  = var.enable_services ? 1 : 0
  role   = aws_iam_role.api_task[0].id
  policy = data.aws_iam_policy_document.api_task[0].json
}

resource "aws_iam_role" "mcp_task" {
  count              = var.enable_services ? 1 : 0
  name               = "${local.services_name}-mcp-task"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume[0].json
}

# Network: clients reach the load balancer on 443 only; only the load balancer reaches the tasks.
resource "aws_security_group" "alb" {
  count       = var.enable_services ? 1 : 0
  name        = "${local.services_name}-alb"
  description = "Internal load balancer for the platform services"
  vpc_id      = var.vpc_id
}

resource "aws_vpc_security_group_ingress_rule" "alb_https" {
  for_each          = var.enable_services ? toset(var.client_cidr_blocks) : toset([])
  security_group_id = aws_security_group.alb[0].id
  description       = "HTTPS from an approved network"
  cidr_ipv4         = each.value
  from_port         = 443
  to_port           = 443
  ip_protocol       = "tcp"
}

resource "aws_security_group" "tasks" {
  count       = var.enable_services ? 1 : 0
  name        = "${local.services_name}-tasks"
  description = "API and MCP server tasks"
  vpc_id      = var.vpc_id
}

resource "aws_vpc_security_group_egress_rule" "alb_to_tasks" {
  for_each                     = var.enable_services ? { api = 8080, mcp = 8000 } : {}
  security_group_id            = aws_security_group.alb[0].id
  description                  = "To the ${each.key} tasks"
  referenced_security_group_id = aws_security_group.tasks[0].id
  from_port                    = each.value
  to_port                      = each.value
  ip_protocol                  = "tcp"
}

resource "aws_vpc_security_group_ingress_rule" "tasks_from_alb" {
  for_each                     = var.enable_services ? { api = 8080, mcp = 8000 } : {}
  security_group_id            = aws_security_group.tasks[0].id
  description                  = "From the load balancer to the ${each.key} tasks"
  referenced_security_group_id = aws_security_group.alb[0].id
  from_port                    = each.value
  to_port                      = each.value
  ip_protocol                  = "tcp"
}

# Outbound HTTPS only: Bedrock, Snowflake, ECR, CloudWatch, Secrets Manager and Entra. The subnets need a NAT
# gateway or VPC endpoints for those AWS services, or the tasks cannot even pull their image; that is not created
# here. Narrow this rule to the endpoints and Snowflake's addresses where the network allows it. An OTLP collector
# on 4317 or 4318 is not reachable through this rule: use an HTTPS collector endpoint or add a rule for it.
resource "aws_vpc_security_group_egress_rule" "tasks_https" {
  count             = var.enable_services ? 1 : 0
  security_group_id = aws_security_group.tasks[0].id
  description       = "HTTPS out"
  cidr_ipv4         = "0.0.0.0/0"
  from_port         = 443
  to_port           = 443
  ip_protocol       = "tcp"
}

# The stores that replicas share (Postgres for runs waiting for review, Redis for limits) are not on 443 and are
# not created here. Each entry opens one port from the tasks to the security group of a store that already exists.
# Without an entry the tasks cannot reach it: the API fails to start and the MCP server refuses every partner call.
resource "aws_vpc_security_group_egress_rule" "tasks_stores" {
  for_each                     = var.enable_services ? { for rule in var.store_egress : "${rule.security_group_id}-${rule.port}" => rule } : {}
  security_group_id            = aws_security_group.tasks[0].id
  description                  = "To a shared store"
  referenced_security_group_id = each.value.security_group_id
  from_port                    = each.value.port
  to_port                      = each.value.port
  ip_protocol                  = "tcp"
}

resource "aws_lb" "services" {
  count                      = var.enable_services ? 1 : 0
  name                       = local.services_name
  internal                   = true
  load_balancer_type         = "application"
  subnets                    = var.subnet_ids
  security_groups            = [aws_security_group.alb[0].id]
  drop_invalid_header_fields = true
}

resource "aws_lb_target_group" "api" {
  count       = var.enable_services ? 1 : 0
  name        = "${local.services_name}-api"
  port        = 8080
  protocol    = "HTTP"
  target_type = "ip"
  vpc_id      = var.vpc_id

  health_check {
    path    = "/healthz"
    matcher = "200"
  }
}

resource "aws_lb_target_group" "mcp" {
  count       = var.enable_services ? 1 : 0
  name        = "${local.services_name}-mcp"
  port        = 8000
  protocol    = "HTTP"
  target_type = "ip"
  vpc_id      = var.vpc_id

  # The MCP endpoint has no unauthenticated page. A 401 to a request with no token shows the server is up and
  # refusing unauthenticated calls. It does not exercise token validation.
  health_check {
    path    = "/mcp"
    matcher = "401"
  }
}

resource "aws_lb_listener" "https" {
  count             = var.enable_services ? 1 : 0
  load_balancer_arn = aws_lb.services[0].arn
  port              = 443
  protocol          = "HTTPS"
  ssl_policy        = "ELBSecurityPolicy-TLS13-1-2-2021-06"
  certificate_arn   = var.certificate_arn

  default_action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.api[0].arn
  }
}

resource "aws_lb_listener_rule" "mcp" {
  count        = var.enable_services ? 1 : 0
  listener_arn = aws_lb_listener.https[0].arn
  priority     = 10

  action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.mcp[0].arn
  }

  condition {
    path_pattern {
      values = ["/mcp", "/mcp/*", "/.well-known/oauth-protected-resource*"]
    }
  }
}

resource "aws_ecs_task_definition" "api" {
  count                    = var.enable_services ? 1 : 0
  family                   = "${local.services_name}-api"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 1024
  memory                   = 2048
  execution_role_arn       = aws_iam_role.ecs_execution[0].arn
  task_role_arn            = aws_iam_role.api_task[0].arn

  runtime_platform {
    cpu_architecture        = "ARM64"
    operating_system_family = "LINUX"
  }

  # The review-hold checkpoint needs somewhere to write; everything else in the container is read-only.
  # This volume lives and dies with the task: answers waiting for review are lost when the task is replaced.
  # For real use set checkpoint_backend = "postgres" and pass CHECKPOINT_DSN as a secret from Secrets Manager.
  volume {
    name = "state"
  }

  container_definitions = jsonencode([{
    name                   = "api"
    image                  = local.image
    essential              = true
    command                = ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
    user                   = "10001"
    readonlyRootFilesystem = true
    portMappings           = [{ containerPort = 8080, protocol = "tcp" }]
    mountPoints            = [{ sourceVolume = "state", containerPath = "/app/state" }]
    secrets                = local.service_secrets
    environment = [for key, value in merge(local.service_environment, {
      AGENT_BACKEND           = "llm"
      MODEL_PROVIDER          = "bedrock"
      CHECKPOINT_BACKEND      = var.checkpoint_backend
      CHECKPOINT_SQLITE_PATH  = "/app/state/checkpoints.sqlite" # read only when the backend is sqlite
      TEAM_TOKEN_BUDGETS_JSON = var.team_token_budgets_json
      API_REPLICAS            = tostring(var.api_desired_count) # the API refuses to start as one of several without shared stores
    }) : { name = key, value = value }]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.service["api"].name
        awslogs-region        = var.region
        awslogs-stream-prefix = "api"
      }
    }
  }])
}

resource "aws_ecs_task_definition" "mcp" {
  count                    = var.enable_services ? 1 : 0
  family                   = "${local.services_name}-mcp"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 512
  memory                   = 1024
  execution_role_arn       = aws_iam_role.ecs_execution[0].arn
  task_role_arn            = aws_iam_role.mcp_task[0].arn

  runtime_platform {
    cpu_architecture        = "ARM64"
    operating_system_family = "LINUX"
  }

  container_definitions = jsonencode([{
    name                   = "mcp"
    image                  = local.image
    essential              = true
    command                = ["python", "mcp_server.py"]
    user                   = "10001"
    readonlyRootFilesystem = true
    portMappings           = [{ containerPort = 8000, protocol = "tcp" }]
    secrets                = local.mcp_secrets
    environment = [for key, value in merge(local.service_environment, {
      MCP_HOST         = "0.0.0.0"
      MCP_PORT         = "8000"
      MCP_TENANCY      = var.mcp_tenancy
      MCP_REPLICAS     = tostring(var.mcp_desired_count)
      MCP_RESOURCE_URL = var.mcp_public_url
      MCP_ISSUER_URL   = "https://login.microsoftonline.com/${var.entra_tenant_id}/v2.0"
    }) : { name = key, value = value }]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.service["mcp"].name
        awslogs-region        = var.region
        awslogs-stream-prefix = "mcp"
      }
    }
  }])
}

resource "aws_ecs_service" "api" {
  count           = var.enable_services ? 1 : 0
  name            = "api"
  cluster         = aws_ecs_cluster.services[0].id
  task_definition = aws_ecs_task_definition.api[0].arn
  desired_count   = var.api_desired_count
  launch_type     = "FARGATE"

  # One task: never two at once, because the second would start with holds and budgets of its own. The price is
  # an outage on every deployment. More than one task shares its stores, so they are replaced in turn.
  deployment_minimum_healthy_percent = var.api_desired_count == 1 ? 0 : 50
  deployment_maximum_percent         = var.api_desired_count == 1 ? 100 : 200

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  network_configuration {
    subnets          = var.subnet_ids
    security_groups  = [aws_security_group.tasks[0].id]
    assign_public_ip = false
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.api[0].arn
    container_name   = "api"
    container_port   = 8080
  }

  depends_on = [aws_lb_listener.https]
}

resource "aws_ecs_service" "mcp" {
  count           = var.enable_services ? 1 : 0
  name            = "mcp"
  cluster         = aws_ecs_cluster.services[0].id
  task_definition = aws_ecs_task_definition.mcp[0].arn
  desired_count   = var.mcp_desired_count
  launch_type     = "FARGATE"

  deployment_minimum_healthy_percent = var.mcp_desired_count == 1 ? 0 : 50
  deployment_maximum_percent         = var.mcp_desired_count == 1 ? 100 : 200

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  network_configuration {
    subnets          = var.subnet_ids
    security_groups  = [aws_security_group.tasks[0].id]
    assign_public_ip = false
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.mcp[0].arn
    container_name   = "mcp"
    container_port   = 8000
  }

  depends_on = [aws_lb_listener_rule.mcp]
}
