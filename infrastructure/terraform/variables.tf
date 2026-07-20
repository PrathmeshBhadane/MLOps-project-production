variable "aws_region" {
  description = "AWS Deployment Region"
  type        = string
  default     = "us-east-1"
}

variable "environment" {
  description = "Deployment Environment (development, staging, production)"
  type        = string
  default     = "production"
}

variable "vpc_id" {
  description = "VPC ID for EKS Cluster"
  type        = string
  default     = "vpc-0123456789abcdef0"
}

variable "subnet_ids" {
  description = "Subnet IDs for EKS Cluster"
  type        = list(string)
  default     = ["subnet-0123", "subnet-4567"]
}

variable "db_username" {
  description = "RDS PostgreSQL Master Username"
  type        = string
  default     = "mlops_admin"
}

variable "db_password" {
  description = "RDS PostgreSQL Master Password"
  type        = string
  sensitive   = true
  default     = "SuperSecretMLOpsPass123!"
}
