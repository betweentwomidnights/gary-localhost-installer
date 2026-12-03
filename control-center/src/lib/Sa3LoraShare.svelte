<script lang="ts" module>
  export interface SharedLora {
    submission: string;
    name: string;
    entryId: string;
    displayName: string;
    /** Seconds since 1970. */
    sharedAt: number;
    state: "uploading" | "pending" | "approved" | "declined" | "withdrawn";
    reason: string | null;
    published: { id: string; version: number } | null;
  }

  // The intake's rules, so a refusal shows here before anything is uploaded.
  const ID_RE = /^[a-z0-9][a-z0-9_-]{0,47}$/;
  const RESERVED = new Set(["none", "default", "defaults"]);
  const HTTPS_RE = /^https:\/\/[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+(\/[A-Za-z0-9._~/@:+=?#-]*)?$/;

  export function registryId(name: string): string {
    return name.toLowerCase().replace(/[^a-z0-9_-]+/g, "-").replace(/^[-_]+/, "").slice(0, 48);
  }

  export function validId(id: string): boolean {
    return ID_RE.test(id) && !RESERVED.has(id);
  }

  export function validLink(url: string): boolean {
    return url.length <= 300 && HTTPS_RE.test(url);
  }

  /** A link as it will be sent: trimmed, and without YouTube's `si` share
   * tracker, which is usually the only reason a YouTube link has an "&". */
  export function cleanLink(url: string): string {
    const trimmed = url.trim();
    if (!/^https:\/\/([a-z0-9-]+\.)*(youtube\.com|youtu\.be)(\/|$)/i.test(trimmed)) return trimmed;
    return trimmed
      .replace(/([?&])si=[^&#]*(&?)/, (_, separator: string, next: string) => (next ? separator : ""))
      .replace(/\?(#|$)/, "$1");
  }

  /** Why the registry would refuse an address, said about the address. */
  export function addressProblem(url: string): string | null {
    if (!url) return "needs an address";
    if (!/^https:\/\//i.test(url)) return "must start with https://";
    if (url.length > 300) return "is longer than 300 characters";
    const bad = url.slice("https://".length).match(/[^A-Za-z0-9._~/@:+=?#-]/);
    if (bad) return bad[0] === " " ? "can't contain spaces" : `can't contain “${bad[0]}”`;
    return validLink(url) ? null : "isn't a web address the registry accepts";
  }
</script>

<script lang="ts">
  import { invoke } from "@tauri-apps/api/core";
  import { listen } from "@tauri-apps/api/event";
  import { onMount } from "svelte";

  let {
    name,
    blockedReason = null,
    sending = $bindable(false),
    onShared,
    onBack,
  }: {
    name: string;
    blockedReason?: string | null;
    /** True while it uploads, so the modal can keep its back button still. */
    sending?: boolean;
    onShared: (shared: SharedLora) => void;
    onBack: () => void;
  } = $props();

  // svelte-ignore state_referenced_locally
  let id = $state(registryId(name));
  let displayName = $state("");
  let description = $state("");
  let triggerWord = $state("");
  let author = $state("");
  let links: { label: string; url: string }[] = $state([]);

  let dice: Record<string, string[]> | null = $state(null);
  let diceError: string | null = $state(null);
  let progress = $state({ sent: 0, total: 0 });
  let error: string | null = $state(null);

  let allPrompts: string[] = $derived(dice ? Object.values(dice as Record<string, string[]>).flat() : []);
  let promptCount = $derived(allPrompts.length);
  let samplePrompts = $derived(allPrompts.slice(0, 3));
  let linkProblem = $derived.by(() => {
    for (const link of links) {
      if (!link.label.trim()) return "give each link a label.";
      const problem = addressProblem(cleanLink(link.url));
      if (problem) return `the address for “${link.label.trim()}” ${problem}.`;
    }
    return null;
  });
  let ready = $derived(!sending && !blockedReason && !!dice && validId(id) && !linkProblem);
  let percent = $derived(Math.floor((100 * progress.sent) / Math.max(1, progress.total)));

  onMount(() => {
    invoke<Record<string, string[]>>("get_sa3_share_dice", { name })
      .then((result) => (dice = result))
      .catch((cause) => (diceError = String(cause)));
    const stop = listen<{ name: string; sent: number; total: number }>("sa3-share-progress", (event) => {
      if (event.payload.name === name) progress = { sent: event.payload.sent, total: event.payload.total };
    });
    return () => void stop.then((unlisten) => unlisten());
  });

  async function share(event: SubmitEvent) {
    event.preventDefault();
    if (!ready) return;
    sending = true;
    error = null;
    progress = { sent: 0, total: 0 };
    try {
      const shared = await invoke<SharedLora>("share_sa3_lora", {
        name,
        form: {
          id,
          displayName: displayName.trim() || null,
          description: description.trim() || null,
          triggerWord: triggerWord.trim() || null,
          author: author.trim() || null,
          links: links.map((link) => ({ label: link.label.trim(), url: cleanLink(link.url) })),
        },
      });
      onShared(shared);
    } catch (cause) {
      error = String(cause);
    } finally {
      sending = false;
    }
  }
</script>

<form class="share" onsubmit={share} aria-label="share {name}">
  <div class="body">
    send <strong>{name}</strong> to the gary4local registry. a person listens to every upload before it is listed;
    you can withdraw it until then, and anyone can ask for a listed LoRA to be taken down.
  </div>
  {#if blockedReason}<div class="warning">{blockedReason}</div>{/if}

  <div class="form-grid">
    <label class="field">
      <span>registry name: what people install it as</span>
      <input type="text" bind:value={id} maxlength="48" disabled={sending} aria-invalid={!validId(id)} />
      {#if !validId(id)}<span class="hint bad">lowercase letters, numbers, - and _, starting with a letter or number.</span>{/if}
    </label>
    <label class="field">
      <span>title (optional)</span>
      <input type="text" bind:value={displayName} maxlength="64" placeholder={id} disabled={sending} />
    </label>
    <label class="field">
      <span>description (optional)</span>
      <textarea bind:value={description} maxlength="1000" rows="3" disabled={sending}
        placeholder="what it sounds like, what it was trained on"></textarea>
    </label>
    <div class="pair">
      <label class="field">
        <span>trigger word (optional)</span>
        <input type="text" bind:value={triggerWord} maxlength="64" disabled={sending} />
      </label>
      <label class="field">
        <span>credited as (optional; blank is anonymous)</span>
        <input type="text" bind:value={author} maxlength="64" disabled={sending} />
      </label>
    </div>

    <div class="field">
      <span>links (optional): credit the artists it learned from, or your own page</span>
      {#each links as link, index (index)}
        <div class="link-row">
          <input type="text" bind:value={link.label} maxlength="40" placeholder="label" aria-label="link {index + 1} label" disabled={sending} />
          <input type="text" bind:value={link.url} maxlength="300" placeholder="https://" aria-label="link {index + 1} address" disabled={sending}
            onblur={() => (link.url = cleanLink(link.url))} />
          <button type="button" class="quiet" aria-label="remove link {index + 1}" disabled={sending}
            onclick={() => (links = links.filter((_, i) => i !== index))}>×</button>
        </div>
      {/each}
      {#if linkProblem}<span class="hint bad">{linkProblem}</span>{/if}
      {#if links.length < 4}
        <div><button type="button" disabled={sending} onclick={() => (links = [...links, { label: "", url: "" }])}>add a link</button></div>
      {/if}
    </div>
  </div>

  <div class="dice">
    {#if diceError}
      <div class="error-note" role="alert">{diceError}</div>
    {:else if dice}
      <div class="note">
        its {promptCount} dice prompts go with it{samplePrompts.length ? `, such as “${samplePrompts.join("”, “")}”` : ""}.
      </div>
    {:else}
      <div class="note">reading its dice prompts...</div>
    {/if}
  </div>

  {#if error}<div class="error-note" role="alert">{error}</div>{/if}

  <div class="actions">
    {#if sending}
      <div class="progress" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow={percent} aria-label="sharing {name}">
        <div class="bar" style:width="{percent}%"></div>
      </div>
      <span class="phase">{progress.total && progress.sent === progress.total ? "handing it to the reviewers..." : `uploading ${percent}%`}</span>
    {:else}
      <button type="submit" class="accent" disabled={!ready}>share for review</button>
      <button type="button" onclick={onBack}>cancel</button>
    {/if}
  </div>
</form>

<style>
  .body {
    margin-top: 12px;
    font-size: 13px;
    color: var(--text-primary);
    line-height: 1.55;
  }

  .form-grid {
    display: grid;
    gap: 12px;
    margin-top: 14px;
  }

  .pair {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }

  .field {
    display: grid;
    gap: 6px;
  }

  .field > span {
    font-size: 11px;
    color: var(--text-secondary);
  }

  .field .hint.bad {
    color: #ff8f8f;
  }

  textarea {
    resize: vertical;
    font: inherit;
  }

  .link-row {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 2fr) auto;
    gap: 8px;
  }

  .note,
  .warning,
  .error-note {
    margin-top: 8px;
    font-size: 11px;
    line-height: 1.45;
    word-break: break-word;
  }

  .note {
    color: var(--text-secondary);
  }

  .warning {
    color: #ffcb8f;
  }

  .error-note {
    color: #ff8f8f;
  }

  .dice {
    margin-top: 12px;
  }

  .actions {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 14px;
  }

  .accent {
    background: var(--accent);
    border-color: var(--accent);
    color: white;
  }

  .quiet {
    min-width: 32px;
  }

  .progress {
    flex: 1;
    height: 4px;
    background: rgba(255, 255, 255, 0.08);
    overflow: hidden;
  }

  .bar {
    height: 100%;
    background: var(--accent);
    transition: width 0.15s linear;
  }

  .phase {
    font-size: 11px;
    color: var(--text-secondary);
    white-space: nowrap;
  }

  @media (max-width: 700px) {
    .pair {
      grid-template-columns: 1fr;
    }
  }
</style>
