#!/usr/bin/env bash
set -euo pipefail

PROFILE="${AWS_PROFILE:-ps-sandbox}"
REGION="${AWS_REGION:-us-east-1}"
PROJECT_TAG="ortho-agent-lab"

echo "Verifying AWS caller identity for profile '$PROFILE'..."
USER_ARN="$(aws sts get-caller-identity --profile "$PROFILE" --query 'Arn' --output text)"
USER_NAME="${USER_ARN##*/}"
echo "Authenticated as user: $USER_NAME (account ID masked for log hygiene)"

DIRTY=0

# 1. Check non-terminated EC2 instances tagged Project=ortho-agent-lab (or any non-terminated in sandbox)
INSTANCES="$(aws ec2 describe-instances --profile "$PROFILE" --region "$REGION" \
  --filters "Name=instance-state-name,Values=pending,running,shutting-down,stopping,stopped" \
  --query 'Reservations[*].Instances[*].InstanceId' --output text)"
if [[ -n "$INSTANCES" ]]; then
  echo "AUDIT FAIL: Non-terminated EC2 instances found: $INSTANCES" >&2
  DIRTY=1
else
  echo "OK: 0 active/stopped EC2 instances."
fi

# 2. Check non-default VPCs tagged Project=ortho-agent-lab
VPCS="$(aws ec2 describe-vpcs --profile "$PROFILE" --region "$REGION" \
  --filters "Name=tag:Project,Values=$PROJECT_TAG" \
  --query 'Vpcs[*].VpcId' --output text)"
if [[ -n "$VPCS" ]]; then
  echo "AUDIT FAIL: Leftover VPCs tagged Project=$PROJECT_TAG: $VPCS" >&2
  DIRTY=1
else
  echo "OK: 0 project VPCs remaining."
fi

# 3. Check EBS volumes tagged Project=ortho-agent-lab
VOLS="$(aws ec2 describe-volumes --profile "$PROFILE" --region "$REGION" \
  --filters "Name=tag:Project,Values=$PROJECT_TAG" \
  --query 'Volumes[*].VolumeId' --output text)"
if [[ -n "$VOLS" ]]; then
  echo "AUDIT FAIL: Leftover EBS volumes tagged Project=$PROJECT_TAG: $VOLS" >&2
  DIRTY=1
else
  echo "OK: 0 project EBS volumes remaining."
fi

# 4. Check IAM roles starting with ortho-agent-lab-
ROLES="$(aws iam list-roles --profile "$PROFILE" \
  --query "Roles[?starts_with(RoleName, '${PROJECT_TAG}-')].RoleName" --output text)"
if [[ -n "$ROLES" ]]; then
  echo "AUDIT FAIL: Leftover IAM roles found: $ROLES" >&2
  DIRTY=1
else
  echo "OK: 0 project IAM roles remaining."
fi

# 5. Check S3 buckets starting with ortho-agent-lab-
BUCKETS="$(aws s3api list-buckets --profile "$PROFILE" \
  --query "Buckets[?starts_with(Name, '${PROJECT_TAG}-')].Name" --output text)"
if [[ -n "$BUCKETS" ]]; then
  echo "AUDIT FAIL: Leftover S3 buckets found: $BUCKETS" >&2
  DIRTY=1
else
  echo "OK: 0 project S3 buckets remaining."
fi

# 6. Check DynamoDB tables starting with ortho-agent-lab-
TABLES="$(aws dynamodb list-tables --profile "$PROFILE" --region "$REGION" \
  --query "TableNames[?starts_with(@, '${PROJECT_TAG}-')]" --output text)"
if [[ -n "$TABLES" ]]; then
  echo "AUDIT FAIL: Leftover DynamoDB tables found: $TABLES" >&2
  DIRTY=1
else
  echo "OK: 0 project DynamoDB tables remaining."
fi

if [[ "$DIRTY" -ne 0 ]]; then
  echo "AWS cleanup audit FAILED." >&2
  exit 1
fi

echo "AWS cleanup audit PASSED: 0 leftover resources."
