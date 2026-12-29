# Deploy to Fly.io

This puts your Instance on [Fly.io](https://fly.io), on your own subdomain, from your laptop. You need `flyctl`, a Fly account, and an Instance folder at `./instance` that works locally.

Your Instance folder is copied into the image, and the image goes to your private Fly registry. Never put secrets in that folder.

## Settings for a public Instance

In `instance/settings.yaml`:

```yaml
allowed_origins:
  - https://example.com
client_ip_header: Fly-Client-IP
turnstile:
  site_key: your-site-key
```

- `allowed_origins`: the site that shows the chat. Other sites are rejected.
- `client_ip_header`: without it, all Visitors share one rate limit, because lulu sees only Fly's proxy.
- `turnstile`: create a widget for your site's hostname in the Cloudflare dashboard. It gives you a site key, which is public, and a secret key.

In `fly.toml`, set `primary_region` to the [region](https://docs.fly.io/reference/regions/) nearest your Visitors.

## First deploy

App names are unique across Fly, so pick your own:

```sh
export FLY_APP=your-app-name
fly apps create $FLY_APP
```

Set the secrets. This way the keys stay out of your shell history: run the command, paste the lines, then press Ctrl+D.

```sh
fly secrets import --stage
ANTHROPIC_API_KEY=...
TURNSTILE_SECRET_KEY=...
```

Deploy:

```sh
fly deploy --ha=false
```

Keep `--ha=false`. The logs and the daily budget are in one SQLite file on one volume, so lulu must run on one Machine. The first deploy creates the volume.

## Subdomain

```sh
fly certs add chat.example.com
fly certs setup chat.example.com
```

The second command shows the DNS records to add. If your DNS is on Cloudflare, set the records to **DNS only** (grey cloud). With the proxy on, `Fly-Client-IP` holds Cloudflare's address, so Visitors share rate limits.

Check it:

```sh
fly certs check chat.example.com
curl https://chat.example.com/config
```

## Update

After you change the Notes, the settings or the code, run the same command:

```sh
fly deploy --ha=false
```

## Logs

```sh
fly logs
fly ssh console -C "lulu export"
```

The second one prints the saved messages, if `message_logging` is on. The Machine must be awake, so open `/config` first.

## What to know

- **Sleep:** the Machine suspends when nobody uses it, and the next request wakes it. Set `min_machines_running = 1` to keep it awake.
- **Log retention:** a sleeping Machine deletes nothing. Expired messages go at the next chat, the next start, or within an hour of being awake. Fly also takes daily snapshots of the volume, kept for one day (`snapshot_retention`), and these can hold messages that lulu has deleted.
- **Spending:** `daily_budget_usd` limits the model's cost, not Fly's bill.
