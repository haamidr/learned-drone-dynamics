# Optional secrets for Alertmanager (this folder is gitignored)

Mounted read-only at /etc/alertmanager/secrets. Only this README is committed.

- `slack_webhook`: a Slack incoming-webhook URL, used by the slack receiver in ../alertmanager.yml
- `smtp_password`: the mail account password, for an email receiver (auth_password_file)
