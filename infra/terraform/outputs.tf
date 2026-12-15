output "agent_runtime_arn" {
  value = aws_bedrockagentcore_agent_runtime.agent.agent_runtime_arn
}

output "ecr_repository_url" {
  value = aws_ecr_repository.agent.repository_url
}

output "memory_id" {
  value = aws_bedrockagentcore_memory.agent.id
}

output "services_load_balancer_dns" {
  value       = var.enable_services ? aws_lb.services[0].dns_name : null
  description = "Internal address of the API and the MCP server (HTTPS, port 443)."
}

output "tools_gateway_url" {
  value       = var.enable_gateway_tools ? aws_bedrockagentcore_gateway.tools[0].gateway_url : null
  description = "MCP endpoint of the AgentCore Gateway that serves the identity-free tools."
}
