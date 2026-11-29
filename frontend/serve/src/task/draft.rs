//! Generation with a DFlash drafter, when `--draft` is given.

use super::generate::{
    VISION_PATH, apply_host_tier, attach_kv, chat, check_lowering, config_with_vision, guides,
    lowering, open_vision, queue, ready_ranks, repack_target, user_rules, wants_paged,
};
use super::{Entry, Flag, Load, Pick, phase};
use crate::ranks::{Grids, Links};
use crate::start::Options;
use std::collections::HashMap;
use std::time::Instant;
use tessera_bundle::Bundle;
use tessera_bundle::dflash::DFlash;
use tessera_engine::comm::Transport;
use tessera_engine::sums::Sum;
use tessera_engine::{
    BatchDFlash, CostModel, Drafter, Engine, ModeTokens, Place, PleStore, Recipe, Request,
    Settings, Sink, SpecLen, SpecStats, Speculate, Steps,
};
use tessera_tasks::{Generate, Steer};

pub static ENTRY: Entry = Entry {
    task: "generate",
    pick: Pick::Given(&["--draft"]),
    flags: &[
        Flag::text("--draft", "<path>"),
        ADAPTIVE,
        SPEC_LEN,
        Flag::switch("--reuse-prefix"),
        VISION_PATH,
    ],
    open,
};

/// Picks the draft length from measured acceptance.
pub(super) const ADAPTIVE: Flag = Flag::switch("--spec-adaptive");

/// A fixed or largest draft length.
pub(super) const SPEC_LEN: Flag = Flag {
    name: "--spec-len",
    value: "<k>",
    check: |v| v.parse::<usize>().is_ok_and(|k| k > 0),
};

/// The draft-length policy, at most `limit` tokens.
pub(super) fn spec_len(load: &Load, limit: usize, cost: CostModel, mtp_seeds: bool) -> SpecLen {
    let cap = load.count("--spec-len", limit).min(limit);
    let spec = if load.on("--spec-adaptive") {
        SpecLen::adaptive(cap, cost)
    } else {
        SpecLen::fixed(cap).with_cost(cost)
    };
    if mtp_seeds {
        spec.with_mtp_seeds()
    } else {
        spec
    }
}

/// Opens a ranked target engine and loads its sharded weights.
pub(super) fn open_target(
    load: &Load,
    links: Option<Links>,
    target: Bundle,
    settings: &Settings,
) -> Result<(Engine, Bundle), String> {
    let o = load.options;
    let target = repack_target(load, target)?;
    let mut recipe = lowering(o, target.pins.clone());
    if wants_paged(o, settings) && recipe.kept.page().is_none() {
        recipe.kept = Engine::paged_layout();
    }
    apply_host_tier(o, settings, &target.graph, &mut recipe, false);
    if recipe.config.is_none() {
        recipe.config = target.config.clone();
    }
    let count = target.graph.weights.len() as u32;
    let mut engine = phase(&o.progress, "target", |progress| {
        let mut engine = phase(progress, "compile", |_| {
            o.ranks.open(
                links,
                target.graph.clone(),
                o.max_model_len,
                (&recipe, settings),
            )
        })?;
        if let Some(ple) = target.ple.clone() {
            let store = PleStore::open(ple).map_err(|e| format!("ple store: {e}"))?;
            engine.set_ple(store);
        }
        let shares: Vec<_> = (0..count).map(|at| engine.share(at)).collect();
        let shares = |at: u32| shares[at as usize];
        (target.weights)
            .each_counted(progress, count, shares, |at, w| engine.load_weight(at, w))
            .map_err(|e| format!("target weights: {e}"))?;
        Ok(engine)
    })?;
    ready_ranks(o, &mut engine, &o.progress)?;
    Ok((engine, target))
}

/// The timer, links and rules a speculative entry starts with.
pub(super) struct Begin<'a> {
    pub start: Instant,
    pub links: Option<Links>,
    pub rules: Vec<tessera_bundle::names::Rule>,
    pub at: [u64; 2],
    pub manifest: Option<&'a str>,
    /// The serving mode that refuses guides, if any.
    pub mode: Option<&'static str>,
    pub steps: Steps,
}

/// Refuses `--guided` where guides cannot run, then joins the ranks.
pub(super) fn begin<'a>(load: &'a Load, settings: &Settings, batched: bool) -> Result<Begin<'a>, String> {
    let mode = match (batched, load.options.ranks.alone()) {
        (true, _) => Some("batched speculative decoding"),
        (false, false) => Some("speculative decoding over ranks"),
        (false, true) => None,
    };
    let guided = load.on("--guided");
    if let Some(mode) = mode
        && guided
    {
        return Err(format!("{mode} cannot combine with --guided"));
    }
    let start = Instant::now();
    let links = load
        .options
        .ranks
        .join(settings, &load.options.knobs(), &load.options.progress)?;
    Ok(Begin {
        start,
        links,
        rules: user_rules(settings)?,
        at: [1, load.options.max_model_len as u64],
        manifest: load.given("--manifest"),
        mode,
        steps: if guided { Steps::Masked } else { Steps::Plain },
    })
}

/// The front for `target`, with guides when serving solo.
pub(super) fn front(
    load: &Load,
    mode: Option<&'static str>,
    engine: &Engine,
    target: Bundle,
    settings: &Settings,
) -> Result<Generate, String> {
    let steer = match mode {
        Some(mode) => Steer::Unguided(mode),
        None => Steer::Guided(guides(load, engine, &target.tokenizer, &target.stop)?),
    };
    let chat = chat(target.chat.as_ref())?;
    let vision = open_vision(load.options, target.vision, settings)?;
    Ok(Generate {
        tokenizer: target.tokenizer,
        template: chat.template,
        response: chat.response,
        stop: target.stop,
        steer,
        sampling: true,
        vision,
    })
}

/// Transport and optional sum grid handed to a ranked drafter.
pub(super) type DraftLinks = (Box<dyn Transport>, Option<Box<dyn Sum>>);

/// Shares `links`'s sums and grid across target and drafter.
pub(super) fn split_links(links: Option<Links>) -> (Option<Links>, Option<DraftLinks>) {
    let Some(([sums, control], grids)) = links else {
        return (None, None);
    };
    let [target_sums, draft_sums] = Drafter::share_transport(sums);
    let (target_grids, draft_grid) = match grids {
        Grids::Sums(grid) => {
            let [g0, g1] = Drafter::share_sum(grid);
            (Grids::Sums(g0), Some(g1))
        }
        other => (other, None),
    };
    (
        Some(([target_sums, control], target_grids)),
        Some((draft_sums, draft_grid)),
    )
}

/// Opens a single-rank or TP-sharded drafter and streams its weights.
pub(super) fn open_drafter(
    o: &Options,
    links: Option<DraftLinks>,
    pair: &DFlash,
    settings: &Settings,
) -> Result<Drafter, String> {
    let base = Recipe {
        pins: super::generate::kv_pin(o, pair.pins.clone()),
        sums: o.lower.as_ref().map(|r| r.sums.clone()).unwrap_or_default(),
        ..Recipe::default()
    };
    let recipe = super::generate::dtyped(o, base);
    phase(&o.progress, "dflash", |progress| {
        let mut drafter = phase(progress, "compile", |_| {
            match links {
                Some((sums, grid)) => {
                    let gpu = settings.gpu().is_some();
                    let place = Place::mesh(sums.ranks() as usize, o.ranks.parts().to_vec(), gpu)
                        .with_wire(o.ranks.sum_wire());
                    Drafter::open_ranked(
                        pair.graph.clone(),
                        pair.context,
                        pair.block,
                        pair.mask_token,
                        (&recipe, settings),
                        place,
                        sums,
                        grid,
                    )
                }
                None => Drafter::open(
                    pair.graph.clone(),
                    pair.context,
                    pair.block,
                    pair.mask_token,
                    &recipe,
                    settings,
                ),
            }
            .map_err(|e| e.to_string())
        })?;
        drafter.set_causal(pair.causal);
        let count = drafter.weight_count();
        let shares: Vec<_> = (0..count).map(|at| drafter.share(at)).collect();
        let take = |at, w: &_| drafter.load_weight(at, w);
        pair.weights
            .each_counted(progress, count, |at| shares[at as usize], take)
            .map_err(|e| format!("DFlash drafter weights: {e}"))?;
        Ok(drafter)
    })
}

/// Drives a single-slot speculative decoder loop.
pub(super) trait SpecRun {
    fn generate(&mut self, request: Request, sink: &mut Sink) -> Result<SpecStats, tessera_engine::Error>;
    fn settle(&mut self) -> Result<(), tessera_engine::Error>;
}

impl SpecRun for Speculate<'_> {
    fn generate(&mut self, request: Request, sink: &mut Sink) -> Result<SpecStats, tessera_engine::Error> {
        self.generate(request, sink)
    }
    fn settle(&mut self) -> Result<(), tessera_engine::Error> {
        self.settle()
    }
}

/// Drives a continuous-batching speculative decoder loop.
pub(super) trait SpecBatch {
    fn busy(&self) -> bool;
    fn submit(&mut self, request: Request, sink: Sink);
    fn step(&mut self) -> Result<bool, tessera_engine::Error>;
    fn follow(&mut self) -> Result<(), tessera_engine::Error>;
}

impl SpecBatch for BatchDFlash<'_> {
    fn busy(&self) -> bool {
        self.busy()
    }
    fn submit(&mut self, request: Request, sink: Sink) {
        self.submit(request, sink);
    }
    fn step(&mut self) -> Result<bool, tessera_engine::Error> {
        self.step()
    }
    fn follow(&mut self) -> Result<(), tessera_engine::Error> {
        self.follow()
    }
}

/// Runs rank 0's job loop or follower loop on `batch`.
pub(super) fn drive_batch(
    load: &Load,
    batch: &mut impl SpecBatch,
    generate: Generate,
) -> Result<(), String> {
    if load.options.ranks.follows() {
        load.ready();
        return batch.follow().map_err(|e| e.to_string());
    }
    let mut jobs = queue(load, generate, false);
    while let Some(started) = jobs.pull(batch.busy()) {
        for (request, sink) in started {
            batch.submit(request, sink);
        }
        batch.step().map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Collects backtick and tool-call marker tokens for adaptive mode tracking.
pub(super) fn mode_tokens(generate: &Generate) -> ModeTokens {
    let tok = &generate.tokenizer;
    let mut backticks = HashMap::new();
    for id in tok.matching(|t| t.contains('`')) {
        backticks.insert(id, tok.decode(&[id]));
    }
    let mut tool_open = Vec::new();
    let mut tool_close = Vec::new();
    if let Some(resp) = &generate.response {
        let m = resp.markers();
        for s in m.call_open {
            if let Some(id) = tok.id(s.trim()) {
                tool_open.push(id);
            }
        }
        for s in m.call_close {
            if let Some(id) = tok.id(s.trim()) {
                tool_close.push(id);
            }
        }
    }
    tool_open.sort_unstable();
    tool_open.dedup();
    tool_close.sort_unstable();
    tool_close.dedup();
    ModeTokens {
        backticks,
        tool_open,
        tool_close,
    }
}

/// Runs continuous-batching DFlash decoding across many slots.
fn serve_batch(
    load: &Load,
    engine: &mut Engine,
    drafter: &mut Drafter,
    generate: Generate,
    sl: SpecLen,
    kv_on: bool,
) -> Result<(), String> {
    let adaptive = sl.is_adaptive();
    let mut batch = BatchDFlash::new(engine, drafter)
        .map_err(|e| e.to_string())?
        .with_spec_len(sl);
    if adaptive {
        batch = batch.with_mode_tokens(mode_tokens(&generate));
    }
    if let Some(rows) = load.options.max_batch_rows {
        batch = batch.with_prefill_chunk(rows);
    }
    if load.on("--reuse-prefix") || kv_on {
        batch.reuse();
    }
    drive_batch(load, &mut batch, generate)?;
    let _ = engine.dismiss();
    Ok(())
}

/// Enables per-length levels, confidence priors, and zero-draft fallback.
pub(super) fn fine_conf(sl: SpecLen) -> SpecLen {
    if !sl.is_adaptive() {
        return sl;
    }
    let levels: Vec<usize> = (1..=sl.max_k()).collect();
    sl.with_levels(&levels).with_conf_prior().with_allow_zero()
}

/// Loads a target and DFlash drafter, then answers requests.
fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let draft_arg = load.given("--draft").unwrap_or_default();
    let draft_dir = match draft_arg {
        "auto" => o.model.as_path(),
        other => std::path::Path::new(other),
    };
    let b = begin(load, &settings, o.slots > 1)?;
    let (target_links, draft_links) = split_links(b.links);
    let (start, rules, manifest) = (b.start, b.rules, b.manifest);
    let at = [o.slots as u64, o.max_model_len as u64];
    let config = config_with_vision(o, &settings);
    let pair = phase(&o.progress, "read model", |_| {
        tessera_bundle::dflash::load(
            [&o.model, draft_dir],
            (at, b.steps),
            &rules,
            &config,
            manifest,
        )
        .map_err(|e| e.to_string())
    })?;
    let mut drafter = open_drafter(o, draft_links, &pair, &settings)?;
    let (mut engine, target) = open_target(load, target_links, pair.target, &settings)?;
    let seconds = start.elapsed().as_secs_f64();
    eprintln!(
        "{}: loaded target + dflash (block {}, slots {}) in {seconds:.1} s",
        engine.device(),
        pair.block,
        o.slots,
    );
    let kv_on = attach_kv(o, &settings, &mut engine)?;
    check_lowering(
        o,
        &mut engine,
        Some((o.slots * pair.block).min(settings.own_rows)),
    )?;
    let generate = front(load, b.mode, &engine, target, &settings)?;
    let sl = fine_conf(spec_len(
        load,
        pair.block - 1,
        CostModel::dual_dflash(),
        false,
    ));
    if o.slots > 1 {
        return serve_batch(load, &mut engine, &mut drafter, generate, sl, kv_on);
    }
    let mut spec = Speculate::new(&mut engine, &mut drafter).map_err(|e| e.to_string())?;
    if let Some(rows) = o.max_batch_rows {
        spec = spec.with_prefill_chunk(rows);
    }
    if o.ranks.follows() {
        load.ready();
        return spec.follow().map_err(|e| e.to_string());
    }
    let mut spec = spec.with_spec_len(sl);
    serve(load, &settings, generate, "dflash", &mut spec)?;
    let _ = engine.dismiss();
    Ok(())
}

/// Serves speculative decode jobs over one target and drafter.
pub(super) fn serve(
    load: &Load,
    settings: &Settings,
    generate: Generate,
    label: &str,
    spec: &mut impl SpecRun,
) -> Result<(), String> {
    let mut jobs = queue(load, generate, false);
    while let Some(started) = jobs.pull(false) {
        if started.is_empty() {
            spec.settle().map_err(|e| e.to_string())?;
            continue;
        }
        for (request, mut sink) in started {
            let t0 = Instant::now();
            let stats = spec.generate(request, &mut sink).map_err(|e| e.to_string())?;
            if settings.profile.is_some() && stats.steps > 0 {
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                eprintln!(
                    "{label}: {} tok in {} steps ({:.2} tok/step, {:.1} ms/step, {:.1} ms, dflash {}, mtp {}, sw {})",
                    stats.emitted,
                    stats.steps,
                    stats.mean_step(),
                    ms / stats.steps as f64,
                    ms,
                    stats.dflash_steps,
                    stats.mtp_steps,
                    stats.switches,
                );
            }
        }
    }
    Ok(())
}
