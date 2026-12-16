# Local alert delivery

The optional notification overlay connects the six existing rules to Alertmanager.
Mailpit captures email on the Compose network. Messages stay on this computer.
No external relay, user account, or API token is needed. Only the web UIs are
published, on loopback. Treat the local APIs as trusted development services.
The UI ports can be changed with ALERTMANAGER_PORT and MAILPIT_PORT.
Grafana and Airflow are independent of notification delivery.

## PowerShell from the project root

    $notify = @(
        "-f", "docker/docker-compose.yml",
        "-f", "docker/docker-compose.prometheus.yml",
        "-f", "docker/docker-compose.notifications.yml"
    )
    docker compose @notify config --quiet
    docker compose @notify run --rm --no-deps --entrypoint /bin/amtool alertmanager check-config /etc/alertmanager/alertmanager.yml
    docker compose @notify run --rm --no-deps --entrypoint /bin/promtool prometheus check config /etc/prometheus/prometheus.yml
    docker compose @notify up -d backend mailpit alertmanager prometheus
    docker compose @notify ps
    python -m scripts.notification_smoke --check-only
    python -m scripts.notification_smoke
    python -m pytest -q -rxX

Use the same Compose project name as before. The new mount may recreate Prometheus,
briefly interrupting scraping. Keep its data volume. Other services omitted from
the command may appear as orphans. Leave them in place. Include this overlay after
the Prometheus overlay in future startup commands to retain delivery.
When changing scrape jobs, update the copy in monitoring/notifications/prometheus.yml
as well. An automated test guards against those configurations drifting apart.

## Verify

- http://127.0.0.1:9090/alerts shows rule states.
- http://127.0.0.1:9093 shows active alerts, routing and silences.
- http://127.0.0.1:8025 shows captured emails, including resolved messages.

The read-only check waits for discovery and both APIs. The normal smoke test
also posts one uniquely grouped CloudNotificationProbe to Alertmanager, waits for
the corresponding FIRING email, resolves that same alert and checks RESOLVED.
It does not change backend traffic, prediction records or the six rules. Its
five-minute expiry limits the lifetime of an interrupted probe. The test searches
the latest 100 messages and allows 90 seconds per check. A silence matching
all alerts can suppress the probe. No need to restart Prometheus during a test.

The direct probe bypasses rule evaluation. To verify the full route locally,
look for an email corresponding to an existing firing rule after Prometheus
forwards it. If no rule is firing, CI covers this path in a disposable project:
it deliberately omits the backend and waits for a CloudBackendDown message.
Use --ci-outage only with that isolated, initially empty inbox.

## Timing and silences

Normal alerts group by alert name and severity. Initial notifications wait
15 seconds after delivery to Alertmanager. Changes are grouped at one-minute
intervals and unchanged alerts repeat after four hours. Probe timers are shorter.
These times are additional to the Prometheus rule hold times. A resolved
notification requires a previously delivered firing notification.
The mail inbox keeps up to 250 messages. Named volumes preserve mailbox data,
silences and notification history across recreation.

For planned maintenance open Alertmanager, create a silence with an exact
alertname matcher such as CloudHighDrift, set a short expiry, enter the reason
and author, then verify the match. Expire it after maintenance. This suppresses
delivery while Prometheus continues evaluation. Avoid broad silences.

## Troubleshooting and rollback

    docker compose @notify logs --tail=100 prometheus alertmanager mailpit

Check for a missing rule mount, invalid configuration, a port conflict or SMTP
errors. The application health endpoint and rules still work independently.
To disable local delivery and return to Step 5 without deleting data:

    docker compose @notify stop alertmanager mailpit
    docker compose -f docker/docker-compose.yml -f docker/docker-compose.prometheus.yml up -d --no-deps --force-recreate prometheus

This example uses plaintext SMTP only for the internal test inbox. For an
external channel configure a separate receiver with provider-specific TLS
and secret-file settings outside version control. Keep probe traffic routed
exclusively to Mailpit. Review alert contents and destinations before enabling
external delivery. No external delivery or on-call escalation is enabled here.
