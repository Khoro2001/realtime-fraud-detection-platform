variable "cluster_name" {
  type    = string
  default = "fraud-platform"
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
