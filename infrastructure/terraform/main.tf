# Production Terraform Infrastructure as Code (IaC)
# Provisions AWS EKS Cluster, S3 Bucket for DVC/MLflow Artifacts, ECR Registry, and RDS PostgreSQL

terraform {
  required_version = ">= 1.3.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

# 1. S3 Artifact Storage Bucket
resource "aws_s3_bucket" "mlops_artifacts" {
  bucket        = "mlops-platform-artifacts-${var.environment}"
  force_destroy = false

  tags = {
    Environment = var.environment
    Platform    = "MLOps"
  }
}

# 2. Elastic Container Registry (ECR)
resource "aws_ecr_repository" "serving_repo" {
  name                 = "mlops-prediction-serving"
  image_tag_mutability = "MUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }
}

# 3. RDS PostgreSQL Database for MLflow & Feast
resource "aws_db_instance" "mlops_db" {
  allocated_storage    = 20
  engine               = "postgres"
  engine_version       = "15.3"
  instance_class       = "db.t3.micro"
  db_name              = "mlops_db"
  username             = var.db_username
  password             = var.db_password
  skip_final_snapshot  = true
  publicly_accessible = false
}

# 4. Amazon EKS Kubernetes Cluster
module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "~> 19.0"

  cluster_name    = "mlops-cluster-${var.environment}"
  cluster_version = "1.27"

  vpc_id     = var.vpc_id
  subnet_ids = var.subnet_ids

  eks_managed_node_groups = {
    general = {
      min_size     = 2
      max_size     = 10
      desired_size = 3

      instance_types = ["t3.medium"]
    }
  }
}
