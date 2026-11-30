<script lang="ts">
    import { resolve } from '$app/paths';
    import { layers } from '$lib/crates';

    // Each crate links to its page in the reference.
    const rows = layers();
    const href = (crate: string) => resolve('/reference/crates/[crate=slug]', { crate });
</script>

<ol class="crate-map" aria-label="Workspace crates, foundations first">
    {#each rows as row, depth (depth)}
        <li class="crate-layer">
            {#each row as crate (crate.name)}
                <a class="crate" href={href(crate.name)} title={crate.purpose}>
                    <code>{crate.name}</code>
                    <span>{crate.purpose}</span>
                    {#if crate.deps.length}
                        <span class="crate-deps"
                            >on {#each crate.deps as dep, i (dep)}{i ? ', ' : ''}<code>{dep}</code
                                >{/each}</span
                        >
                    {/if}
                </a>
            {/each}
        </li>
    {/each}
</ol>

<style>
    /* The crate map: one row per dependency layer, foundations at the top. */
    .crate-map {
        list-style: none;
        display: grid;
        gap: var(--space-2);
    }

    .crate-layer {
        display: grid;
        gap: var(--space-2);
        grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr));
        padding-left: var(--space-4);
        border-left: 2px solid var(--border);
    }

    .crate {
        display: flex;
        flex-direction: column;
        gap: var(--space-1);
        padding: var(--space-3) var(--space-4);
        background: var(--bg-2);
        border: 1px solid var(--border);
        border-radius: var(--radius);

        &:hover {
            text-decoration: none;
        }

        &:is(a):hover {
            border-color: var(--fg-accent);
        }

        code {
            font-size: var(--font-size-small);
            font-weight: 600;
            color: var(--fg-1);
        }

        span {
            font: var(--font-small);
            color: var(--fg-3);
        }

        .crate-deps code {
            font-weight: 400;
            color: var(--fg-3);
        }
    }

    /* In a page's prose, a crate's name takes its link's colour, as code in any link there does. */
    :global(.prose) .crate > code {
        color: inherit;
    }
</style>
