# Identity-free tools as a Lambda function behind Amazon Bedrock AgentCore Gateway.
#
# NOT YET APPLIED. `terraform validate` runs in CI (.github/workflows/ci.yml); nothing here has been planned
# against an account. The gateway and target resources follow the AWS provider's documentation as read on
# 2026-12-15 and are the part most likely to need correcting on first plan.
#
# What goes on Lambda and what does not: a gateway calls a Lambda target with its own IAM role and does not pass
# the caller's token. So only tools whose whole input is their arguments live here (lambda_tools.py). The
# governed data tools stay on the MCP server (ecs.tf), which checks the caller's token on every call.

locals {
  tools_name = "${replace(var.name, "_", "-")}-tools"
}

data "archive_file" "tools" {
  count       = var.enable_gateway_tools ? 1 : 0
  type        = "zip"
  output_path = "${path.module}/.build/tools.zip"

  # Exactly two files. Neither imports data access, identity, model or network code (tests/test_lambda_tools.py).
  source {
    content  = file("${path.module}/../../lambda_tools.py")
    filename = "lambda_tools.py"
  }

  source {
    content  = file("${path.module}/../../anomaly.py")
    filename = "anomaly.py"
  }
}

data "aws_iam_policy_document" "tools_assume" {
  count = var.enable_gateway_tools ? 1 : 0

  statement {
    effect  = "Allow"
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_cloudwatch_log_group" "tools" {
  count             = var.enable_gateway_tools ? 1 : 0
  name              = "/aws/lambda/${local.tools_name}"
  retention_in_days = 30
  kms_key_id        = var.logs_kms_key_arn
}

# The function's role may write its own logs and nothing else: no AWS data or model API. (A function outside a
# VPC can still open outbound connections; the code opens none, and tests/test_lambda_tools.py holds that.)
data "aws_iam_policy_document" "tools_execution" {
  count = var.enable_gateway_tools ? 1 : 0

  statement {
    sid       = "OwnLogs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.tools[0].arn}:*"]
  }
}

resource "aws_iam_role" "tools" {
  count              = var.enable_gateway_tools ? 1 : 0
  name               = local.tools_name
  assume_role_policy = data.aws_iam_policy_document.tools_assume[0].json
}

resource "aws_iam_role_policy" "tools" {
  count  = var.enable_gateway_tools ? 1 : 0
  role   = aws_iam_role.tools[0].id
  policy = data.aws_iam_policy_document.tools_execution[0].json
}

resource "aws_lambda_function" "tools" {
  count            = var.enable_gateway_tools ? 1 : 0
  function_name    = local.tools_name
  description      = "Identity-free platform tools for AgentCore Gateway (lambda_tools.py)"
  role             = aws_iam_role.tools[0].arn
  runtime          = "python3.12"
  architectures    = ["arm64"]
  handler          = "lambda_tools.handler"
  filename         = data.archive_file.tools[0].output_path
  source_code_hash = data.archive_file.tools[0].output_base64sha256
  timeout          = 10
  memory_size      = 256

  # A ceiling on how many copies run at once, so a flood of calls has a bounded cost.
  reserved_concurrent_executions = var.tools_reserved_concurrency

  depends_on = [aws_iam_role_policy.tools, aws_cloudwatch_log_group.tools]
}

# The gateway's own role: it may invoke this one function and nothing else.
data "aws_iam_policy_document" "gateway_assume" {
  count = var.enable_gateway_tools ? 1 : 0

  statement {
    effect  = "Allow"
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["bedrock-agentcore.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [local.account_id]
    }

    condition {
      test     = "ArnLike"
      variable = "aws:SourceArn"
      values   = ["arn:aws:bedrock-agentcore:${var.region}:${local.account_id}:*"]
    }
  }
}

data "aws_iam_policy_document" "gateway" {
  count = var.enable_gateway_tools ? 1 : 0

  statement {
    sid       = "InvokeToolsFunction"
    actions   = ["lambda:InvokeFunction"]
    resources = [aws_lambda_function.tools[0].arn]
  }
}

resource "aws_iam_role" "gateway" {
  count              = var.enable_gateway_tools ? 1 : 0
  name               = "${local.tools_name}-gateway"
  assume_role_policy = data.aws_iam_policy_document.gateway_assume[0].json
}

resource "aws_iam_role_policy" "gateway" {
  count  = var.enable_gateway_tools ? 1 : 0
  role   = aws_iam_role.gateway[0].id
  policy = data.aws_iam_policy_document.gateway[0].json
}

# The gateway accepts Entra tokens for the API's audience. Unlike the API it does not check the client allow-list
# or the scope: allowed_clients is left out for the reason given in main.tf. That is acceptable only because the
# tools behind it read nothing; do not put a tool that reads governed data behind this gateway.
resource "aws_bedrockagentcore_gateway" "tools" {
  count           = var.enable_gateway_tools ? 1 : 0
  name            = local.tools_name
  description     = "Identity-free platform tools"
  role_arn        = aws_iam_role.gateway[0].arn
  protocol_type   = "MCP"
  authorizer_type = "CUSTOM_JWT"

  authorizer_configuration {
    custom_jwt_authorizer {
      discovery_url    = "https://login.microsoftonline.com/${var.entra_tenant_id}/v2.0/.well-known/openid-configuration"
      allowed_audience = [var.api_audience]
    }
  }

  depends_on = [aws_iam_role_policy.gateway]
}

resource "aws_bedrockagentcore_gateway_target" "tools" {
  count              = var.enable_gateway_tools ? 1 : 0
  name               = "platform-tools"
  description        = "score_readings and tool_contract (lambda_tools.py)"
  gateway_identifier = aws_bedrockagentcore_gateway.tools[0].gateway_id

  credential_provider_configuration {
    gateway_iam_role {}
  }

  target_configuration {
    mcp {
      lambda {
        lambda_arn = aws_lambda_function.tools[0].arn

        # Kept in step with lambda_tools.TOOL_SCHEMAS by tests/test_lambda_tools.py.
        tool_schema {
          inline_payload {
            name        = "score_readings"
            description = "Flag unusual readings among the numbers you send, per sensor, by modified z-score (median and MAD). Reads no stored data."

            input_schema {
              type = "object"

              property {
                name        = "readings"
                type        = "array"
                description = "Up to 5000 readings, each with sensor_id, value and optionally reading_ts."
                required    = true

                items {
                  type = "object"

                  property {
                    name     = "sensor_id"
                    type     = "string"
                    required = true
                  }

                  property {
                    name     = "value"
                    type     = "number"
                    required = true
                  }

                  property {
                    name = "reading_ts"
                    type = "string"
                  }
                }
              }

              property {
                name        = "threshold"
                type        = "number"
                description = "Modified z-score cut-off, default 3.5."
              }
            }
          }

          inline_payload {
            name        = "tool_contract"
            description = "The contract version and the names of the platform's tools."

            input_schema {
              type = "object"
            }
          }
        }
      }
    }
  }
}
