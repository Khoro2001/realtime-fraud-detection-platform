# The fraud platform runs on the self-healing platform from the previous project: the same
# Terraform module builds the Kubernetes cluster with Prometheus, Alertmanager and autoscaling.
# This project adds Argo CD on top, so everything after the cluster is deployed from Git.
module "platform" {
  # pinned to a commit, so every build gets exactly the same platform
  source         = "git::https://github.com/Khoro2001/self-healing-store-platform.git//infra/terraform?ref=cc3eaab2142d374abe98183c2b4a0507b8f4b13b"
  cluster_name   = var.cluster_name
  chart_versions = var.platform_chart_versions
}

provider "helm" {
  kubernetes {
    config_path = module.platform.kubeconfig_path
  }
}

# GitOps controller: keeps the cluster identical to what is committed in this repository.
resource "helm_release" "argocd" {
  name             = "argocd"
  repository       = "https://argoproj.github.io/argo-helm"
  chart            = "argo-cd"
  version          = var.argocd_chart_version
  namespace        = "argocd"
  create_namespace = true
  timeout          = 600
  wait             = true
  values           = [file("${path.module}/values/argo-cd.yaml")]
}
