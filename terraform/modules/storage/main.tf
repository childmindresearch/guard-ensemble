resource "aws_kms_key" "main_table" {
  deletion_window_in_days = 30
  enable_key_rotation     = true
}

resource "aws_dynamodb_table" "main" {
  name         = "${var.name_prefix}-main"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "pk"
  range_key    = "sk"

  server_side_encryption {
    enabled     = true
    kms_key_arn = aws_kms_key.main_table.arn
  }

  attribute {
    name = "pk"
    type = "S"
  }

  attribute {
    name = "sk"
    type = "S"
  }

  attribute {
    name = "item_kind"
    type = "S"
  }

  global_secondary_index {
    name            = "kind-gsi"
    projection_type = "ALL"

    key_schema {
      attribute_name = "item_kind"
      key_type       = "HASH"
    }

    key_schema {
      attribute_name = "sk"
      key_type       = "RANGE"
    }
  }

  attribute {
    name = "entry_tier"
    type = "S"
  }

  attribute {
    name = "assessed_at"
    type = "S"
  }

  global_secondary_index {
    name            = "tier-gsi"
    projection_type = "ALL"

    key_schema {
      attribute_name = "entry_tier"
      key_type       = "HASH"
    }

    key_schema {
      attribute_name = "assessed_at"
      key_type       = "RANGE"
    }
  }

  attribute {
    name = "mirror_entry_id"
    type = "N"
  }

  global_secondary_index {
    name            = "mirror-entry-gsi"
    projection_type = "KEYS_ONLY"

    key_schema {
      attribute_name = "mirror_entry_id"
      key_type       = "HASH"
    }
  }

  attribute {
    name = "status"
    type = "S"
  }

  global_secondary_index {
    name            = "status-gsi"
    projection_type = "ALL"

    key_schema {
      attribute_name = "status"
      key_type       = "HASH"
    }

    key_schema {
      attribute_name = "item_kind"
      key_type       = "RANGE"
    }
  }

  attribute {
    name = "flagged_at"
    type = "S"
  }

  global_secondary_index {
    name            = "flagged-kind-gsi"
    projection_type = "ALL"

    key_schema {
      attribute_name = "item_kind"
      key_type       = "HASH"
    }

    key_schema {
      attribute_name = "flagged_at"
      key_type       = "RANGE"
    }
  }

  deletion_protection_enabled = true

  point_in_time_recovery { enabled = true }
}

# HuggingFace Cache S3 Bucket---------------------------------------------------

resource "aws_s3_bucket" "model_cache" {
  bucket        = "${var.name_prefix}-model-cache"
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "model_cache" {
  bucket                  = aws_s3_bucket.model_cache.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}
