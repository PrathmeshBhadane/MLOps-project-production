output "s3_bucket_name" {
  description = "Name of the created S3 artifact bucket"
  value       = aws_s3_bucket.mlops_artifacts.bucket
}

output "ecr_repository_url" {
  description = "URL of the created Elastic Container Registry"
  value       = aws_ecr_repository.serving_repo.repository_url
}

output "rds_endpoint" {
  description = "RDS PostgreSQL database endpoint"
  value       = aws_db_instance.mlops_db.endpoint
}

output "eks_cluster_endpoint" {
  description = "Endpoint for AWS EKS Kubernetes Cluster API"
  value       = module.eks.cluster_endpoint
}
