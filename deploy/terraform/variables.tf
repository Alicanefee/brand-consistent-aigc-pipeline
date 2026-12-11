variable "project" {
  description = "Google Cloud project id"
  type        = string
}

variable "region" {
  description = "A region that has L4 GPUs"
  type        = string
  default     = "europe-west4"
}

variable "admin_cidr" {
  description = "Your own IP address, as 203.0.113.7/32"
  type        = string
  validation {
    condition     = can(cidrhost(var.admin_cidr, 0)) && !endswith(var.admin_cidr, "/0")
    error_message = "Give one address or a small range, never 0.0.0.0/0."
  }
}

variable "deletion_protection" {
  description = "Set to false before terraform destroy"
  type        = bool
  default     = true
}
