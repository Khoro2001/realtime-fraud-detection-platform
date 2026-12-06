variable "cluster_name" {
  type    = string
  default = "fraud-platform"
}

# Commit of the self-healing platform module, pinned so every build gets the same platform
variable "platform_ref" {
  type    = string
  default = "cc3eaab2142d374abe98183c2b4a0507b8f4b13b"
}

variable "platform_chart_versions" {
  type = map(string)
  default = {
    "kube-prometheus-stack" = "94.5.0"
    "metrics-server"        = "3.14.0"
  }
}

variable "argocd_chart_version" {
  type    = string
  default = "10.20.4"
}
