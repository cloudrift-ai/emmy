# Provisioning Layer

This package owns *all* VM lifecycle logic for the CLI:

* `emmy deploy cloud` → `provision_cloud_vm()`
* `emmy bench` → `provision_cloud_vm()` (via `benchmark/execution.py`)
* `emmy vm create gpu` → `provision_cloud_vm()`
* `emmy vm create gcp / cloudrift` → provider `create_instance()` directly (single-shot manual)
* `emmy vm available` → `cloudrift.list_available_instance_types()` + `candidates.rentable()`
* `emmy vm delete cloudrift --tag` → `cloudrift.terminate_instances_by_tags()`

`deploy ssh` and fixed-host `bench` go through `host.py` / `remote.py` and don't touch this orchestrator.

## Layout

```
provisioning/
  cloud.py        # orchestrator: provision_cloud_vm + provider dispatch
  lease.py        # durable allocation ownership, deletion, and audit
  candidates.py   # iter_candidates: ordered list of allocation attempts
  errors.py       # CapacityExhausted, TerminalProvisionError
  cloudrift.py    # CloudRift API wrapper (availability/team resolution/create/delete/wait)
  gcp.py          # gcloud-compute wrapper
  ssh.py          # generic wait_for_ssh
  host.py         # RemoteHost abstraction over an existing SSH target
  remote.py       # bare-VM bootstrap (driver/CUDA install, Docker daemon proxy)
  proxy.py        # the HTTP proxy a host reaches the internet through: URL validation, its env, the Docker drop-in
  staging.py      # tar-and-scp helpers used by the deploy layer
  shell.py        # async shell-out helper
  types.py        # VMConnectionInfo dataclass
```

## Allocation model

`provision_cloud_vm()` enumerates *candidates* via `iter_candidates()`. A candidate is one concrete `(provider, instance_type, zone?)` tuple. Order:

1. Filter `hardware.GPU_INSTANCE_TYPES[gpu_name]` by `--provider` if set; else use the full preference-ordered list.
2. For each `(provider, base_type)` entry:
   * **CloudRift** → one candidate per base type.
   * **GCP** → one candidate per zone in `hardware.GPU_GCP_ZONES[gpu_name]` (falls back to `DEFAULT_GCP_ZONE`); all zones for the current base type before advancing to the next entry.

A GPU missing from `GPU_INSTANCE_TYPES`, or mapped only to base types the provider no longer stocks, is
unreachable: `iter_candidates()` raises or yields instance types with no nodes, and the recipe-query availability
annotation quietly reports the deployment as unavailable rather than failing. Every GPU a provider rents must
therefore have a current entry, and the entries stay ordered with the stocked base type first. A recipe may still
name a GPU nobody rents, such as a local card: it is never selected for a rented run. Tests check only that a
recipe's GPU is a known card, so a rented GPU missing its entry is not caught offline.

The orchestrator tries candidates in this order until one succeeds or all are exhausted. Without a provider filter,
fallback follows the hardware table across providers. An explicit `--provider` restricts the entire candidate list,
so callers that request CloudRift are never silently relocated to GCP.

CloudRift rentals can also be pinned to one node (`--node <id-or-hostname>` on `vm create cloudrift` and `deploy
cloud`): the rent request then uses the `ByNodeId` selector instead of `ByInstanceTypeAndLocation`, and
`resolve_node_id()` turns a hostname into the node UUID via `/api/v1/nodes/list` (an operator-only endpoint —
customers pass the UUID). A pinned node has no placement fallback. `provision_cloud_vm(node=…)` keeps only the
CloudRift candidates, sends every request to that node, and stops at the first failure there. The one exception is
`InstanceTypeNotOffered`: a GPU maps to several base types and a node carries one of them, so a request the node
rejects for its instance type moves on to the GPU's next base type, on the same node.

A caller that knows the CloudRift base type can name it (`deploy cloud --instance-type`,
`provision_cloud_vm(instance_type=…)`). It replaces the hardware table's list for the GPU and is the only
candidate, so with a node pin the rental is a single request.

A CloudRift rental opens the ports the caller names (`provision_cloud_vm(ports=…)`): SSH, one host port per engine
service, and the load balancer's when there is one; the default is `[22, 8000, 8080]`. GCP has no per-VM port list.

A CloudRift rental has `provision_cloud_vm(vm_active_timeout=…)` seconds to become Active (default
`DEFAULT_VM_ACTIVE_TIMEOUT`, 1800; `deploy cloud --vm-active-timeout` sets it). One that misses the deadline is
terminated inside `create_instance` and surfaces as `CapacityExhausted`, so the orchestrator advances to the next
candidate. GCP's wait comes from the `create_timeout_flex_start` / `create_timeout_spot` provider keys instead. A
FLEX_START request is valid for exactly that wait (`--request-valid-for-duration`), so GCP stops queueing it when
Emmy moves to the next zone, and a request GCP drops earlier ends the wait as soon as its instance is gone.

Every CloudRift rental carries free-form tags for later filtering on listings. `create_instance` resolves them
through `emmy.config.rental_tags()` — repeatable `--tag` flags win, else the comma-separated `EMMY_RENTAL_TAGS` env
var (how an experiment run or CI job labels its whole rental lane), else the default `emmy` tag.

`providers.cloudrift.team_id` assigns a rental to that exact team UUID, and `validate_team_id_access` proves the API
key can act for the UUID through a team-scoped account request. Automation must pass an explicit UUID rather than
inferring that a key rejected by the user-only team-list endpoint is necessarily team-scoped. `resolve_team_id` remains
available for interactive user keys that can list one exact visible team name. `providers.cloudrift.with_public_ip`
defaults to true for compatibility; callers on a reachable private network can disable public-IP allocation.

For each candidate, the orchestrator makes up to `SAME_CANDIDATE_RETRIES` (= 2) attempts on transient errors. On the contracted exceptions it short-circuits:

| Provider raises | Orchestrator does |
|---|---|
| `CapacityExhausted` | Advance to next candidate immediately. |
| `TerminalProvisionError` | Abort. Propagate to caller. |
| Any other `Exception` | Treat as transient: retry same candidate up to `SAME_CANDIDATE_RETRIES`, then advance. |
| Returns `None` | Treat as soft capacity exhaustion: advance. |

When every candidate is exhausted, the orchestrator returns `None` and logs the last error.

`vm create gpu --exact-gpu-count` filters out provider shapes that would allocate more GPUs than requested. The normal
deploy and benchmark paths retain the hardware table's smallest-fitting GCP behavior.

## Durable allocation lease

Automation can pass a `VmLeaseObserver` to `provision_cloud_vm()`. Before every attempt, the observer refuses to
overwrite an active handle. Each provider then records its deletion handle immediately after allocation and before
readiness or SSH polling; once ready, the orchestrator adds connection details and marks the lease active. This
explicit lifecycle replaces interception of provider internals and preserves the handle if the process is interrupted
after allocation.

`emmy vm create gpu --lease PATH --owner ID` and `emmy deploy cloud --lease PATH --owner ID` enable the observer
(`add_lease_arguments` / `lease_observer` are the shared flag registration and construction; a dry run rents nothing
and writes no lease). `emmy vm delete lease` validates the exact owner,
deletes only the recorded handle, retries and polls provider state, then marks the lease deleted. `emmy vm audit
lease` independently fails while that handle remains active. A missing lease is an idempotent no-op; an owner mismatch
is always a hard refusal. CloudRift's `Deactivating` state acknowledges that termination is scheduled, so cleanup and
lease audit accept it without waiting for the provider's asynchronous transition to a terminal state.

Run-unique automation may add a second ownership check with `terminate_instances_by_tags()`. It requires at least one
non-empty tag, lists instances carrying every supplied tag across the caller's visible personal/team scope, terminates
all nonterminal matches in one request, and polls until none remain. The complete run-specific tag set is the safety
boundary; broad or empty tag cleanup is invalid.

**Timing:** `bench` (`benchmark/execution.py`) wraps `provision_cloud_vm()` → `vm_provision` and `provision_remote()`
→ `remote_provision` in a timer. These run once per `ExecutionGroup` (shared VM) but are seeded into each task's timer,
so every task's result reflects its host's stand-up cost. `vm_provision` is omitted for pre-allocated/fixed/local hosts
(no VM created). See `emmy/commands/ARCHITECTURE.md` → Timing metrics.

## Command source staging

An explicitly local command host bypasses remote provisioning and SSH. Its transport runs a local shell in an owned
process group and terminates descendants on timeout, cancellation, or shell exit. Local staging validates the declared
paths and records provenance while leaving execution in the live checkout; callers must keep that source stable.

Command recipes stage only the Git-visible files under their declared paths: tracked and untracked files are included,
while ignored files are excluded. `command.strict` rejects dirty selected paths before any transfer. Staging returns
the invoking worktree's revision and path-scoped dirty flag to the benchmark runner, which records that source instead
of deriving provenance from the installed package or a reused remote source tree.

## Error contract

`errors.py` defines two exceptions that providers raise to communicate intent:

* **`CapacityExhausted`** — the current candidate has no capacity. Raised for CloudRift HTTP 503/429 on rent, CloudRift `Inactive` / `Failed` terminal status / readiness timeout, GCP `ZONE_RESOURCE_POOL_EXHAUSTED` / `QUOTA_EXCEEDED` / `STOCKOUT` in `gcloud create` stderr, and GCP RUNNING-status timeout. Recoverable by trying a different candidate.
* **`TerminalProvisionError`** — auth, malformed request, anything that will recur on any candidate. Raised for CloudRift HTTP 4xx (other than 429) and unrecognized non-zero `gcloud create` exit. Not recoverable; propagated to caller.

Anything else a provider raises is treated as transient by the orchestrator.

## Orphan cleanup invariant

**A provider's `create_instance` must never leave a VM behind that the caller can't see.** If `create_instance` returns
a `VMConnectionInfo`, the caller owns the VM and is responsible for delete. If it raises, the provider attempts to
terminate any partially-provisioned instance before re-raising. When an allocation observer is present, the durable
lease remains the final cleanup authority even if provider cleanup or the caller is interrupted.

This invariant lets the orchestrator iterate candidates without leaking orphans:

* `cloudrift.create_instance` wraps `wait_for_status` in try/except and calls `_terminate_instance` on any exception or `None` return.
* `gcp.create_instance` wraps the post-`gcloud create` flow (`wait_for_status`, external-IP fetch, SSH wait) and runs `gcloud delete` on any exception. The pre-create classification branch (`_classify_create_failure`) only fires when nothing was provisioned, so no cleanup is needed there.

Both providers swallow termination errors and log them — the original failure is what the orchestrator needs to classify the next move, not a cascade from cleanup.

## CloudRift image selection

`cloudrift.select_image_url` maps the resolved instance type to one of three VM images:

| Instance prefix       | Image                                                  | Why                                                              |
|-----------------------|--------------------------------------------------------|------------------------------------------------------------------|
| `mi*` (AMD Instinct)  | `DEFAULT_IMAGE_URL_AMD` (Ubuntu + ROCm)                | ROCm kernel module                                               |
| `v100*`, `p100*`      | `DEFAULT_IMAGE_URL_NVIDIA_PROPRIETARY` (R580 proprietary) | Pre-Turing NVIDIA GPUs have no GSP and can't load the open kernel modules baked into the default image |
| anything else (NVIDIA)| `DEFAULT_IMAGE_URL_NVIDIA` (R580 open)                 | Standard path for Turing-and-newer                               |

Mismatches leave the GPU unusable because the wrong kernel-module flavor is on disk. The proprietary-driver image
mirrors the recipe CloudRift's `rift-console` surfaces only for hosts whose `brand_short` matches `/\bV100|P100\b/`.

## NVSwitch hosts need Fabric Manager

On NVSwitch-connected baseboards — V100 SXM3 (DGX-2/HGX-2) and the SXM A100/H100 HGX boards — the switch fabric must
be trained before CUDA will initialize. Until it is, `nvidia-smi` cheerfully lists every GPU while each process dies
at `cudaGetDeviceCount()` with `error 802: system not yet initialized`, so the failure surfaces deep inside engine
worker startup and reads like a model or engine bug rather than a missing host service.

`remote._ensure_fabric_manager` closes that gap as the last `provision_remote` step. It detects an NVSwitch host from a
non-empty `/proc/driver/nvidia-nvswitch/devices/` and is a no-op everywhere else, including when the service is already
running. Fabric Manager refuses to run against a mismatched driver, so the package is pinned to the running driver's
exact version, resolved out of `apt-cache madison` rather than guessed — Ubuntu's archive and NVIDIA's CUDA repo
publish different revision suffixes (`-1`, `-1ubuntu1`, `-0ubuntu0.24.04.1`) for the same driver.

## Hosts behind an HTTP proxy

`deploy ssh --vm-proxy URL` and `deploy cloud --vm-proxy URL` describe a host that reaches the internet only through
an HTTP proxy: an on-prem VLAN with no default route and, typically, no working DNS — so name the proxy by IP; a
hostname draws a warning, since only the host itself could resolve it. `proxy.py` owns the pieces. `proxy_url`
validates the flag (`http://` or `https://`, a host and a port; credentials are allowed and registered with
`redact.py`, so no log line shows them). `proxy_env` spells the six variables — `HTTP_PROXY`, `HTTPS_PROXY`,
`NO_PROXY` and their lower-case twins, because Go and Docker read the upper case and curl only the lower.
`docker_proxy_dropin` renders the systemd drop-in.

`RemoteHost(proxy=…)` prefixes every command with an `export` of those variables. sudo resets the environment, so
this is what carries the proxy into the provisioning steps that fetch: the Docker install script, the NVIDIA
container-toolkit keyring and apt repo, the CUDA apt repo with its driver and toolkit packages, and Fabric Manager.
`provision_remote` then, once Docker is known to be installed and before anything is pulled, writes
`/etc/systemd/system/docker.service.d/http-proxy.conf` and restarts the daemon — only when the file's content differs,
so a redeploy onto the same host does not bounce Docker — and runs `curl -x URL https://registry-1.docker.io/v2/` on
the host. Any HTTP status back (401 without registry credentials) proves the proxy forwards to it; a connect failure or
raises `RuntimeError` naming the proxy, minutes before `docker compose pull` would have failed. The deploy layer
carries the same URL in `DeployParams.proxy` into the compose environment and the weight-download container.

`NO_PROXY` is fixed at `localhost,127.0.0.1,::1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16`: the host itself and the
private ranges the VLAN and Docker's networks live in.

## CloudRift API protocol version

Every CloudRift request carries an envelope `{"version": API_VERSION, "data": {...}}`. The server versions its public
types by calendar date and decodes each request against the newest declared schema whose date is `<= API_VERSION` (an
unknown in-between date silently resolves *down* to the nearest older schema). `API_VERSION` (`cloudrift.py`) is pinned
to `2026-12-17`: `instances/list` and `instances/terminate` reject any older date with `unsupported version`, while
`instances/rent` resolves it down to `2026-09-08`. From `2026-12-28` on, `instances/rent` takes a different `network`
field in place of `with_public_ip`, so a later pin needs a change to the rent request. Pin to a date rather than
`~upcoming` (CloudRift's own client default) so a future server release can't change request/response shapes under us.
When the server stops accepting the pinned date, move the pin to the oldest date every endpoint used here accepts.

CloudRift API behaviours the client relies on:

* **Availability.** `instance-types/list` exposes per-variant `available_nodes`. Automated selection treats a variant
  as available when that count is positive and does not use public-IP capacity as a selection constraint.
* **Team ownership.** `instances/rent.team_id` makes the team account own the rental. A user API key must belong to the
  selected team; CloudRift rejects a mismatched team rather than falling back to the user's personal account.

* **`instances/list` mask.** v058 added a `mask` (`with_connection_info` / `with_hardware_info` / `with_usage_info`,
  all default-false) and honours it for v058+ callers — older callers were force-fed `ALL`. `_get_instance_info` sends
  `{"with_connection_info": True}` only: `host_address` / `port_mappings` / login info are gated behind that flag, while
  `status` and `virtual_machines` (the `ready` flag + credentials) are ungated. We read no hardware/usage fields, so
  leaving those flags off lets the server skip those lookups. **Dropping the mask would null out host/port and break
  SSH.**
* **`Failed` status.** A rental that failed to start has the status `Failed` and the reason in `error_alert.Failed`
  (`cause`, `user_message`). `wait_for_status` treats `Failed` as terminal regardless of the caller's `fail_statuses`
  and logs `user_message`, so a failed rental fails fast with a reason instead of polling until timeout (the `None`
  return then flows through the orphan-cleanup path to `CapacityExhausted`).
* **`Unknown` status.** The rental's node isn't reporting, and the VM may still run. It never counts as ended:
  `wait_for_status` keeps polling, and the cleanup paths still terminate the rental.

## Adding a new provider

See `commands/ARCHITECTURE.md` § *Adding a New VM Provider*. The provider's `create_instance` must:

1. Raise `CapacityExhausted` on no-capacity / no-stock signals.
2. Raise `TerminalProvisionError` on credentials / bad-request errors.
3. Terminate any orphan it created before re-raising or returning `None`.
4. Return `VMConnectionInfo` (with `delete_info` set) on success.

Then add it to `_provision_candidate` in `cloud.py` and to `iter_candidates` if it has zone- or region-style fan-out.
