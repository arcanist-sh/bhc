//! The Core optimization pipeline, as the compiler driver runs it after
//! lowering and specialization.
//!
//! It lives here rather than in the driver so that every front end runs the
//! same passes in the same order: the native and WASM compilers through
//! `bhc-driver`, and the browser playground, which cannot link the driver.
//!
//! The order, per `rules/013-optimization.md`:
//!
//! 1. The simplifier, to a fixpoint.
//! 2. Demand analysis and worker/wrapper (lazy profiles only), then a short
//!    simplifier round if any function was split.
//! 3. Dictionary specialization, then a short simplifier round if anything
//!    was specialized.
//! 4. Fold/`enumFromTo` fusion (Numeric profile only), last, so no later
//!    simplifier round inlines the loop it builds.

use bhc_intern::Symbol;
use bhc_session::{OptLevel, Profile};
use rustc_hash::FxHashSet;

use crate::simplify::{self, SimplifyConfig, SimplifyStats};
use crate::CoreModule;

/// What the pipeline did, for the caller to log.
#[derive(Debug, Default)]
pub struct OptimizeReport {
    /// The first simplifier run.
    pub simplify: SimplifyStats,
    /// Functions split by worker/wrapper.
    pub worker_wrapper: usize,
    /// The simplifier round after worker/wrapper, if one ran.
    pub after_worker_wrapper: Option<SimplifyStats>,
    /// Dictionary method selections specialized.
    pub specialized: usize,
    /// The simplifier round after specialization, if one ran.
    pub after_specialize: Option<SimplifyStats>,
    /// Folds over `enumFromTo` fused into loops (Numeric profile).
    pub fused: usize,
}

/// Optimize `core` in place. Does nothing at `OptLevel::None`.
///
/// `exported_names` are the module's exports when it has an export list;
/// the simplifier keeps them even when unused locally.
pub fn optimize_module(
    core: &mut CoreModule,
    opt_level: OptLevel,
    profile: Profile,
    exported_names: Option<FxHashSet<Symbol>>,
) -> OptimizeReport {
    let mut report = OptimizeReport::default();
    if opt_level == OptLevel::None {
        return report;
    }
    let config = SimplifyConfig {
        exported_names,
        // The guaranteed list-fusion patterns are the Numeric profile's
        // performance contract.
        fuse_lists: profile == Profile::Numeric,
        ..SimplifyConfig::from_opt_level(opt_level)
    };
    report.simplify = simplify::simplify_module(core, &config);

    if matches!(
        profile,
        Profile::Default | Profile::Server | Profile::Realtime
    ) {
        let demands = crate::demand::analyze_module(&core.bindings);
        report.worker_wrapper = crate::worker_wrapper::apply_worker_wrapper(core, &demands);
        if report.worker_wrapper > 0 {
            let cleanup = SimplifyConfig {
                max_iterations: 4,
                ..config.clone()
            };
            report.after_worker_wrapper = Some(simplify::simplify_module(core, &cleanup));
        }
    }

    report.specialized = crate::specialize::specialize_dictionaries(core);
    if report.specialized > 0 {
        let cleanup = SimplifyConfig {
            max_iterations: 4,
            ..config.clone()
        };
        report.after_specialize = Some(simplify::simplify_module(core, &cleanup));
    }

    if profile == Profile::Numeric {
        report.fused = simplify::fuse::fuse_fold_enum_module(core);
    }
    report
}
