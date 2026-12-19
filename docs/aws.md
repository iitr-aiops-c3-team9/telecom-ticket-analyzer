# AWS setup (TASK-03)

Project account `992839646494`, region `us-east-1`, Free plan (paid from credits). Everything is tagged `Project=iitr-capstone`.

| Resource | Name / ID | Notes |
|---|---|---|
| S3 bucket | `aiops-iit-project` | Private (all public access blocked), SSE-S3. `raw/` = PDFs + datasets, `reports/` = exports |
| IAM role + instance profile | `iitr-capstone-ec2-role` | This bucket only, this log group only, plus `AmazonSSMManagedInstanceCore`. No access keys |
| CloudWatch log group | `/iitr-capstone/ticket-analyzer` | 14-day retention |
| Security group | `iitr-capstone-streamlit-sg` (`sg-06d64f2cfe3d88195`) | Inbound 8501 from the owner's IP only. No SSH port |
| EC2 | `iitr-capstone-app` (`i-08d5c9bd2e3339501`) | t3.small, Amazon Linux 2023, Python 3.11, 20 GB gp3 encrypted, 2 GB swap, IMDSv2, standard CPU credits |

## Daily use (local, with `aws login --profile iitr-capstone`)

```bash
export AWS_PROFILE=iitr-capstone AWS_REGION=us-east-1
aws ec2 stop-instances  --instance-ids i-08d5c9bd2e3339501   # stop when not needed: saves ~$0.60/day
aws ec2 start-instances --instance-ids i-08d5c9bd2e3339501
aws ec2 describe-instances --instance-ids i-08d5c9bd2e3339501 --query 'Reservations[0].Instances[0].PublicIpAddress' --output text
```

- The public IP **changes after every stop/start**. The app is at `http://<ip>:8501`.
- Shell access: AWS console → EC2 → instance → Connect → Session Manager (no key file needed).
- Allow another IP (teammate or demo):
  `aws ec2 authorize-security-group-ingress --group-id sg-06d64f2cfe3d88195 --protocol tcp --port 8501 --cidr <ip>/32`
- Upload datasets: `python -m scripts.generate_data --upload` (uses `AWS_PROFILE` from `.env`).

## Cost (approx.)

t3.small ~$0.50/day + public IP ~$0.12/day while running; disk ~$0.05/day always. S3, logs and SSM are near $0 at this size. Watch the remaining credits in Billing → Free plan: the account closes if credits run out on the Free plan.
