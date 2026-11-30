// The one place that defines the site's structure. `docsSite()` hands the tracks, the parts and
// the entry documents to the content database, and the pages `@mvarble/mesearch-workflow` shares
// read this module as `$site`, with defaults for what it leaves out.

export const SITE = {
    name: 'skoro',
    tagline: 'Write a probabilistic model once. Run any inference on it.',
    description:
        'Skoro is a Rust library for writing a probabilistic model once, generatively, and running ' +
        'different inference algorithms on it, built for models that grow, branch and are ' +
        'estimated over time.',
    repo: 'https://github.com/mvarble/skoro',
    branch: 'main',
    // TODO: bump when the crates are versioned for release.
    version: '0.0.0',
} as const;

export interface Track {
    id: string;
    title: string;
    /** A short label for the top bar. */
    short: string;
    blurb: string;
}

// The tracks of pages, in reading order. A page belongs to the track named by its folder under
// `content/`, and is placed within it by its `order` frontmatter. Pages say what skoro *is*: they
// are rewritten as the library changes, and what they used to say lives on in the archive.
export const TRACKS: Track[] = [
    {
        id: 'start',
        title: 'Start here',
        short: 'Start',
        blurb: 'What skoro is, who it is for, and how to read the rest of these docs.',
    },
    {
        id: 'guide',
        title: 'Guide (top-down)',
        short: 'Guide',
        blurb:
            'Start from what a user writes, such as a model, a distribution or a density, and ' +
            'dig into the machinery only when you need it.',
    },
    {
        id: 'concepts',
        title: 'Concepts (bottom-up)',
        short: 'Concepts',
        blurb:
            'Build skoro from its foundations, one idea at a time and in dependency order, so ' +
            'that each rests only on the ones before it.',
    },
    {
        id: 'reference',
        title: 'Reference',
        short: 'Reference',
        blurb: 'Crate map, glossary, notation, and project status.',
    },
];

// The two collections beside the tracks of pages: the mathematics, which is read as a third
// track after the guide and the concepts, and the archive.
export const MATH = {
    id: 'math',
    title: 'Mathematics',
    short: 'Math',
    blurb:
        'The mathematics skoro rests on, told from the beginning. Each note takes up one idea and ' +
        'rests only on the notes before it, so that read in order they are the whole of it.',
};

export interface Part {
    id: string;
    title: string;
    blurb: string;
}

// The parts of the mathematics, in reading order. A math note belongs to the part its `part`
// frontmatter names, and is placed within it by its `order`. Read part by part, the notes are one
// story: each rests only on the notes before it, which the build checks against its `depends_on`.
export const MATH_PARTS: Part[] = [
    {
        id: 'geometry',
        title: 'Spaces and their charts',
        blurb:
            'Manifolds with a retraction, derivatives read in their charts and computed by ' +
            'automatic differentiation, and the spaces built from them: products, quotients, the ' +
            'rotations and the rigid motions.',
    },
    {
        id: 'probability',
        title: 'Probability on those spaces',
        blurb:
            'Models built forward from conditional densities, densities carried through charts, ' +
            'the normal distribution on a manifold, and the weight of a draw.',
    },
    {
        id: 'estimation',
        title: 'Least squares and Gaussian approximations',
        blurb:
            'The mode of a posterior and how it is found: Newton steps and trust regions, a ' +
            'model of normals as least squares, its linearization read as a model and as a ' +
            'Gaussian, the normal equations and their elimination, the Kalman filter, damping, ' +
            'the Laplace approximation, Fisher scoring, and a table of the two vocabularies.',
    },
];

export const ARCHIVE = {
    id: 'archive',
    title: 'Archive',
    short: 'Archive',
    blurb:
        'How each part of skoro came to be: the mathematics worked out for it, the implementation ' +
        'it was given, and the plan it was built by, kept as they were approved.',
    // The paragraph the archive's page opens with.
    about:
        'An entry is opened for each piece of development and moves through its stages: for a ' +
        'feature, the mathematics, then the implementation, the plan, the build, and last the ' +
        'pages that say what the feature made true. What each stage approved is kept here as it ' +
        'was approved. When the library later changes, a new entry revises the old one rather ' +
        'than rewriting it.',
};

// The math notes are the third track a reader reads, after the guide and the concepts: the
// navigation lists them before the reference, which is looked up.
export const NAV = { mathBefore: 'reference' };

// What `llms.txt` says of the pages, after "Every document below links to its Markdown source."
export const LLMS = {
    about:
        'The pages have two reading orders: the Guide is top-down (start from usage), and ' +
        'Concepts is bottom-up (from the foundations up). Mathematics is listed in the order it ' +
        'is read: each note rests only on the notes before it, and none depends on skoro. The ' +
        'pages say what skoro is now; the Archive keeps how each part came to be, and may ' +
        'describe what has since changed.',
};

// How an entry's stages are named on its page; the others are their names, capitalized.
export const STAGE_LABELS: Record<string, string> = {
    math: 'Mathematics',
    implementation: 'Implementation',
    plan: 'Plan',
    build: 'Build',
    publish: 'Publish',
    writeup: 'Writeup',
};

// The documents an archive entry may hold, in the order they are written.
export const DOCUMENTS = [
    { name: 'math', title: 'Mathematics' },
    { name: 'writeup', title: 'Writeup' },
    { name: 'implementation', title: 'Implementation' },
    { name: 'plan', title: 'Plan' },
] as const;

export const KIND_LABELS: Record<string, string> = {
    feature: 'Feature',
    decision: 'Decision',
    chore: 'Chore',
};

export const STATUS_LABELS: Record<string, string> = {
    active: 'In progress',
    done: 'Done',
    abandoned: 'Abandoned',
};
